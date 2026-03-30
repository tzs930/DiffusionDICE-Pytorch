"""
Diffusion-DexDICE: Diffusion policy trained with DexDICE advantage guidance.

Data format follows references/train.py:
  - preprocess_dataset  ->  MDPReplayBuffer / InitObsBuffer
  - Three data sources: expert (performant), safe, mixed (unlabeled)

The diffusion score network is pre-trained with behaviour cloning
(pretrain_behavior.py), then the DexDICE guidance weight network w_t
is trained with DICE-based importance weights:

    A(s,a) = r_disc(s,a) + lambda*safe_ind(s,a) + gamma*nu(s') - nu(s)

Usage
-----
python main_dex_diffusion_DICE.py --config configs/dex_diffusion.yaml --pid 0
"""

import os
import sys
sys.path.insert(0, '/mnt/nfs/dexdice_rebuttal/DiffusionDICE-Pytorch')
import copy
import time
import tqdm
import argparse

import numpy as np
import torch
import yaml
import wandb

from diffusion_DICE.schedule import marginal_prob_std as marginal_prob_std_fn_factory
from diffusion_DICE.loss import loss_fn as score_matching_loss
from diffusion_DICE.dex_model import ScoreNetDex

# DexDICE data infrastructure (assumes the codebase is on PYTHONPATH)
from dex_core.replay_buffer import InitObsBuffer, MDPReplayBuffer
from dex_core.preprocess import preprocess_dataset


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

METADRIVE_ENVS = ['SafeMetaDrive-easydense-v0', 'SafeMetaDrive-easymean-v0', 'SafeMetaDrive-easysparse-v0', 
                  'SafeMetaDrive-mediumdense-v0', 'SafeMetaDrive-mediummean-v0', 'SafeMetaDrive-mediumsparse-v0', 
                  'SafeMetaDrive-harddense-v0', 'SafeMetaDrive-hardmean-v0', 'SafeMetaDrive-hardsparse-v0']
BULLET_ENVS = ['SafetyAntCircle-v0', 'SafetyAntRun-v0', 'SafetyBallCircle-v0', 'SafetyBallRun-v0',
               'SafetyDroneCircle-v0', 'SafetyDroneRun-v0', 'SafetyCarCircle-v0', 'SafetyCarRun-v0']


def _num_trajs_to_list(num_trajs, types):
    """
    Normalise num_trajs config value to a list expected by preprocess_dataset.
      - None / 'null'  ->  [-1, ...] (use all)
      - int            ->  [int, ...]  (same count for every type)
      - list           ->  as-is, replacing None entries with -1
    """
    n = len(types)
    if num_trajs is None:
        return [-1] * n
    if isinstance(num_trajs, int):
        return [num_trajs] * n
    return [(-1 if v is None else int(v)) for v in num_trajs]


def make_env(env_id: str):
    """Create an environment that matches env_id (safety-gym / bullet / MetaDrive)."""
    if env_id in BULLET_ENVS:
        import bullet_safety_gym
        import gymnasium as gym
        return gym.make(env_id)
    if env_id in METADRIVE_ENVS:
        import gym as gym_old
        import dsrl.offline_metadrive
        modified = env_id.replace('SafeMetaDrive-', 'OfflineMetadrive-')
        return gym_old.make(modified)
    import safety_gymnasium as safety_gym
    return safety_gym.make(env_id)


def _tt(array, device: str) -> torch.Tensor:
    """numpy -> float32 tensor on device."""
    return torch.tensor(array, dtype=torch.float32, device=device)


def sample_batch(
    expert_rb: MDPReplayBuffer,
    safe_rb:   MDPReplayBuffer,
    mixed_rb:  MDPReplayBuffer,
    init_obs_buf: InitObsBuffer,
    batch_size: int,
    obs_standardize: bool,
    device: str,
) -> dict:
    """Sample one mini-batch from all three replay buffers and the init-obs buffer."""
    expert_b = expert_rb.random_batch(batch_size, standardize=obs_standardize)
    safe_b   = safe_rb.random_batch(batch_size,   standardize=obs_standardize)
    mixed_b  = mixed_rb.random_batch(batch_size,  standardize=obs_standardize)
    init_obs = init_obs_buf.random_batch(batch_size, standardize=obs_standardize)

    return {
        'expert_s': _tt(expert_b['observations'],      device),
        'expert_a': _tt(expert_b['actions'],           device),
        'safe_s':   _tt(safe_b['observations'],        device),
        'safe_a':   _tt(safe_b['actions'],             device),
        'mixed_s':  _tt(mixed_b['observations'],       device),
        'mixed_a':  _tt(mixed_b['actions'],            device),
        'mixed_s_': _tt(mixed_b['next_observations'],  device),
        'init_s':   _tt(init_obs,                      device),
    }


# -----------------------------------------------------------------------------
# Behaviour-cloning pre-training for the diffusion actor
# -----------------------------------------------------------------------------

def pretrain_behavior(
    score_model: ScoreNetDex,
    mixed_rb:    MDPReplayBuffer,
    marginal_prob_std_fn,
    configs:     dict,
    device:      str,
    obs_standardize: bool = False,
):
    """
    Pre-train the diffusion score network (actor) with denoising
    score-matching on the mixed dataset.  Mirrors pretrain_behavior.py
    but uses the replay buffer instead of a D4RL DataLoader.
    """
    bc_epochs     = int(configs['diffusion'].get('bc_epochs', 200))
    bc_lr         = float(configs['diffusion'].get('bc_lr', 1e-4))
    bc_batch_size = int(configs['diffusion'].get('bc_batch_size', 4096))
    steps_per_epoch = int(configs['diffusion'].get('bc_steps_per_epoch', 1000))
    save_path     = configs['train'].get('save_policy_path', './checkpoints/dex_diffusion')
    os.makedirs(save_path, exist_ok=True)

    optimizer = torch.optim.Adam(score_model.parameters(), lr=bc_lr)
    print(f"Pre-training diffusion actor (BC) for {bc_epochs} epochs "
          f"({steps_per_epoch} steps/epoch, batch={bc_batch_size}) ...")

    tqdm_epoch = tqdm.trange(bc_epochs, desc="BC pretrain")
    for epoch in tqdm_epoch:
        total_loss, n = 0.0, 0
        for _ in range(steps_per_epoch):
            batch = mixed_rb.random_batch(bc_batch_size, standardize=obs_standardize)
            s = _tt(batch['observations'], device)
            a = _tt(batch['actions'],      device)

            score_model.condition = s
            loss = score_matching_loss(score_model, a, marginal_prob_std_fn)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            score_model.condition = None

            total_loss += loss.item()
            n += 1

        avg = total_loss / n
        tqdm_epoch.set_description(f"BC loss: {avg:.5f}")

        # Save periodically so progress is not lost on interruption
        if (epoch + 1) % 50 == 0 or epoch == bc_epochs - 1:
            ckpt_path = os.path.join(save_path, "bc_pretrained.pt")
            torch.save(score_model.state_dict(), ckpt_path)
            print(f"  BC checkpoint saved (epoch {epoch+1}/{bc_epochs})")

    ckpt_path = os.path.join(save_path, "bc_pretrained.pt")
    print(f"BC pretrained actor saved to {ckpt_path}")
    return ckpt_path


# -----------------------------------------------------------------------------
# Discriminator pre-training  (mirrors DexDICE.train pretrain block)
# -----------------------------------------------------------------------------

def pretrain_discriminators(
    critic,
    expert_rb:    MDPReplayBuffer,
    safe_rb:      MDPReplayBuffer,
    mixed_rb:     MDPReplayBuffer,
    pretrain_steps: int,
    batch_size: int,
    obs_standardize: bool,
    device: str,
):
    """
    Warm-start expert and safety discriminators, then initialise the
    uncertainty threshold from the full safe dataset (mirrors DexDICE).
    """
    print(f"Pre-training discriminators for {pretrain_steps} steps ...")
    for step in range(pretrain_steps + 1):
        expert_b = expert_rb.random_batch(batch_size, standardize=obs_standardize)
        safe_b   = safe_rb.random_batch(batch_size,   standardize=obs_standardize)
        mixed_b  = mixed_rb.random_batch(batch_size,  standardize=obs_standardize)

        data = {
            'expert_s': _tt(expert_b['observations'], device),
            'expert_a': _tt(expert_b['actions'],      device),
            'safe_s':   _tt(safe_b['observations'],   device),
            'safe_a':   _tt(safe_b['actions'],        device),
            'mixed_s':  _tt(mixed_b['observations'],  device),
            'mixed_a':  _tt(mixed_b['actions'],       device),
        }
        ld, luc = critic._update_disc_once(data)

        if step % 2000 == 0:
            print(f"  pretrain {step:6d}: disc_loss={ld:.4f}  uc_disc_loss={luc:.4f}")

    # Initialise uncertainty threshold from the whole safe dataset
    # (same approach as DexDICE: use raw observations from _observations)
    safe_n   = safe_rb._size
    safe_s   = _tt(safe_rb._observations[:safe_n], device)
    safe_a   = _tt(safe_rb._actions[:safe_n],      device)
    safe_s_a = torch.cat([safe_s, safe_a], dim=-1)
    with torch.no_grad():
        scores = critic.uc_disc_network(safe_s_a).cpu().numpy()
    critic.uncertainty_threshold = float(np.quantile(scores, critic.safe_quantile))
    print(f"  Uncertainty threshold initialised to {critic.uncertainty_threshold:.4f}")


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------

def evaluate_policy(
    score_model: ScoreNetDex,
    env,
    configs: dict,
    num_evaluation: int = 10,
    diffusion_steps: int = 15,
    add_absorbing_state: bool = False,
    obs_mean=None,
    obs_std=None,
):
    """
    Evaluate the diffusion policy in the environment.
    Handles both old (gym) and new (gymnasium) step APIs.
    Returns (mean_return, std_return, mean_cost, std_cost).

    During evaluation, inference_sample is forced to 1 to avoid the O(KxT)
    per-step DPM cost (K candidate actions x T diffusion steps).
    eval_diffusion_steps from config overrides diffusion_steps if set.
    """
    cost_threshold = configs['train'].get('cost_threshold', float('inf'))
    eval_diffusion_steps = int(
        configs['diffusion'].get('eval_diffusion_steps', diffusion_steps)
    )
    rets, costs = [], []

    # Temporarily force inference_sample=1 so evaluation is fast.
    # The diffusion guidance already steers samples toward high-advantage
    # regions; extra candidates add little benefit at eval time.
    orig_inference_sample = score_model.inference_sample
    score_model.inference_sample = 1

    score_model.eval()
    for _ in range(num_evaluation):
        result = env.reset()
        # gymnasium API returns (obs, info); old gym returns obs
        obs_ = result[0] if isinstance(result, tuple) else result
        done = False
        ep_ret, ep_cost = 0.0, 0.0

        while not done:
            if add_absorbing_state:
                obs = np.concatenate([obs_, [0.0]])
            else:
                obs = obs_

            if obs_mean is not None:
                obs = (obs - obs_mean[0]) / (obs_std[0] + 1e-8)

            actions = score_model.select_actions(
                obs[np.newaxis], diffusion_steps=eval_diffusion_steps
            )
            action = actions[0] if isinstance(actions, list) else actions

            step_result = env.step(action)
            if len(step_result) == 6:
                next_obs_, rew, cost, terminate, truncated, info = step_result
            elif len(step_result) == 5:
                next_obs_, rew, terminate, truncated, info = step_result
                cost = info.get('cost', 0.0)
            else:
                next_obs_, rew, done_flag, info = step_result
                terminate, truncated = done_flag, False
                cost = info.get('cost', 0.0)

            ep_ret  += rew
            ep_cost += cost
            obs_     = next_obs_
            done     = terminate or truncated

        rets.append(ep_ret)
        costs.append(ep_cost)

    score_model.inference_sample = orig_inference_sample
    score_model.train()
    n = len(rets)
    return (
        float(np.mean(rets)),  float(np.std(rets)  / np.sqrt(n)),
        float(np.mean(costs)), float(np.std(costs) / np.sqrt(n)),
    )


# -----------------------------------------------------------------------------
# Training loop
# -----------------------------------------------------------------------------

def run_dex_diffusion_DICE(
    configs: dict,
    score_model: ScoreNetDex,
    expert_rb:    MDPReplayBuffer,
    safe_rb:      MDPReplayBuffer,
    mixed_rb:     MDPReplayBuffer,
    init_obs_buf: InitObsBuffer,
    env,
    obs_mean=None,
    obs_std=None,
):
    device           = configs['device']
    batch_size       = configs['train']['batch_size']
    total_iteration  = int(configs['train']['total_iteration'])
    eval_freq        = int(configs['train']['eval_freq'])
    save_freq        = configs['train'].get('save_freq', 10_000)
    obs_standardize  = configs['replay_buffer']['standardize_obs']
    add_absorbing    = configs['replay_buffer']['use_absorbing_state']
    save_policy_path = configs['train'].get('save_policy_path', None)
    diffusion_steps  = configs['diffusion'].get('diffusion_steps', 15)
    num_evals        = int(configs['train'].get('num_evals', 10))
    use_wandb        = configs.get('use_wandb', True)

    tqdm_iter = tqdm.trange(0, total_iteration + 1)
    best_score = -1e9

    for iteration in tqdm_iter:
        data = sample_batch(
            expert_rb, safe_rb, mixed_rb, init_obs_buf,
            batch_size, obs_standardize, device,
        )

        # -- Update nu and lambda (+ discriminators if prior_learning_during_train) --
        score_model.v[0].update_v0(data)

        # -- Update guidance weight network w_t ----------------------------
        wt_loss = score_model.v[0].update_wt(data)

        tqdm_iter.set_description(f"w_t loss: {wt_loss:.5f}")

        # -- Evaluation ----------------------------------------------------
        if iteration % eval_freq == 0:
            ret_mean, ret_std, cost_mean, cost_std = evaluate_policy(
                score_model, env, configs,
                num_evaluation=num_evals,
                diffusion_steps=diffusion_steps,
                add_absorbing_state=add_absorbing,
                obs_mean=obs_mean,
                obs_std=obs_std,
            )
            lam = score_model.v[0].lambda_.item()
            print(
                f"iter {iteration}: ret={ret_mean:.2f}+/-{ret_std:.2f}  "
                f"cost={cost_mean:.2f}+/-{cost_std:.2f}  lambda={lam:.3f}"
            )
            if use_wandb:
                wandb.log(
                    {
                        'eval/return':     ret_mean,
                        'eval/cost':       cost_mean,
                        'train/wt_loss':   wt_loss,
                        'train/lambda':    lam,
                    },
                    step=iteration,
                )

            if ret_mean > best_score and save_policy_path:
                best_score = ret_mean
                os.makedirs(save_policy_path, exist_ok=True)
                torch.save(
                    score_model.state_dict(),
                    os.path.join(save_policy_path, 'dex_diffusion_best.pt'),
                )

        # -- Checkpoint ----------------------------------------------------
        if iteration % save_freq == 0 and save_policy_path:
            os.makedirs(save_policy_path, exist_ok=True)
            torch.save(
                score_model.v[0].state_dict(),
                os.path.join(
                    save_policy_path,
                    f'dex_critic_iter{iteration}.pt',
                ),
            )

    # -- Final save --------------------------------------------------------
    if save_policy_path:
        os.makedirs(save_policy_path, exist_ok=True)
        torch.save(
            score_model.state_dict(),
            os.path.join(save_policy_path, 'dex_diffusion_last.pt'),
        )
        print(f"Model saved to {save_policy_path}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def train(configs: dict):
    device = configs['device']
    seed   = configs['train']['seed']
    torch.manual_seed(seed)
    np.random.seed(seed)

    env_id = configs['env_id']
    print(f"** Environment: {env_id}")
    env = make_env(env_id)

    add_absorbing = configs['replay_buffer']['use_absorbing_state']
    if add_absorbing:
        obs_dim = env.observation_space.low.size + 1
    else:
        obs_dim = env.observation_space.low.size
    action_dim = env.action_space.low.size

    # -- Load datasets ------------------------------------------------------
    print("** Preprocessing datasets ...")
    dataset_path = configs['dataset']['dataset_path']

    expert_cfg = configs['dataset']['expert']
    expert_data_dict, n_expert = preprocess_dataset(
        dataset_path,
        expert_cfg['types'],
        expert_cfg['start_indices'],
        num_rollouts=_num_trajs_to_list(expert_cfg['num_trajs'], expert_cfg['types']),
        use_absorbing_state=add_absorbing,
        max_episode_len=env.spec.max_episode_steps,
    )
    init_obs_list = [expert_data_dict['initial_observations']]

    safe_cfg = configs['dataset']['safe']
    if safe_cfg['types']:
        safe_data_dict, n_safe = preprocess_dataset(
            dataset_path,
            safe_cfg['types'],
            safe_cfg['start_indices'],
            num_rollouts=_num_trajs_to_list(safe_cfg['num_trajs'], safe_cfg['types']),
            use_absorbing_state=add_absorbing,
            max_episode_len=env.spec.max_episode_steps,
        )
        init_obs_list.append(safe_data_dict['initial_observations'])
    else:
        safe_data_dict, n_safe = None, 0

    mixed_cfg = configs['dataset']['mixed']
    if mixed_cfg['types']:
        mixed_data_dict, n_mixed = preprocess_dataset(
            dataset_path,
            mixed_cfg['types'],
            mixed_cfg['start_indices'],
            num_rollouts=_num_trajs_to_list(mixed_cfg['num_trajs'], mixed_cfg['types']),
            use_absorbing_state=add_absorbing,
            max_episode_len=env.spec.max_episode_steps,
        )
        init_obs_list.append(mixed_data_dict['initial_observations'])
    else:
        mixed_data_dict, n_mixed = None, 0

    print(f"  expert: {n_expert}  safe: {n_safe}  mixed: {n_mixed}")

    # -- Replay buffers -----------------------------------------------------
    max_buf = configs['replay_buffer']['max_replay_buffer_size']

    expert_rb = MDPReplayBuffer(max_buf, env, obs_dim=obs_dim)
    expert_rb.add_path(expert_data_dict)

    safe_rb = MDPReplayBuffer(max_buf, env, obs_dim=obs_dim)
    if safe_data_dict is not None:
        safe_rb.add_path(safe_data_dict)

    mixed_rb = MDPReplayBuffer(max_buf, env, obs_dim=obs_dim)
    if mixed_data_dict is not None:
        mixed_rb.add_path(mixed_data_dict)

    init_obs_buf = InitObsBuffer(env, np.concatenate(init_obs_list))

    # -- Observation standardisation ----------------------------------------
    obs_std_flag = configs['replay_buffer']['standardize_obs']
    act_std_flag = configs['replay_buffer']['standardize_act']
    obs_mean, obs_std = None, None

    if obs_std_flag or act_std_flag:
        obs_mean, obs_std, act_mean, act_std = expert_rb.calculate_statistics(
            standardize_obs=obs_std_flag,
            standardize_act=act_std_flag,
        )
        init_obs_buf.set_statistics(obs_mean, obs_std)
        safe_rb.set_statistics(obs_mean, obs_std, act_mean, act_std)
        mixed_rb.set_statistics(obs_mean, obs_std, act_mean, act_std)

    # -- Build args-like namespace for ScoreNetDex --------------------------
    import types
    args = types.SimpleNamespace(
        device=device,
        hidden_dim=configs['diffusion'].get('hidden_dim', 256),
        n_hidden=configs['diffusion'].get('n_hidden', 2),
        alpha=float(configs['train']['alpha']),
        gamma=float(configs['train'].get('gamma', 0.99)),
        M=int(configs['diffusion'].get('M', 16)),
        inference_sample=int(configs['diffusion'].get('inference_sample', 4)),
        wt_lr=float(configs['diffusion'].get('wt_lr', 3e-4)),
        value_lr=float(configs['train'].get('lr_nu', 3e-4)),
        disc_lr=float(configs['train'].get('lr_disc', 3e-4)),
        lambda_lr=float(configs['train'].get('lr_lambda', 3e-4)),
        weight_decay=float(configs['train'].get('weight_decay', 1e-4)),
        lambda_starts=float(configs['train'].get('lambda_starts', 0.0)),
        disc_gp_weight=float(configs['train'].get('disc_gp_weight', 10.0)),
        uc_disc_gp_weight=float(configs['train'].get('uc_disc_gp_weight',0.0)),
        nu_gp_weight=float(configs['train'].get('nu_gp_weight', 10.0)),
        disc_steps=int(configs['train'].get('disc_steps', 1)),
        prior_learning_during_train=bool(
            configs['train'].get('prior_learning_during_train', True)
        ),
        safe_quantile=float(configs['train'].get('disc_quantile', 0.01)),
        uncertainty_threshold_update_freq=int(
            configs['train'].get('threshold_update_freq', 1000)
        ),
        use_lr_schedule=bool(configs['train'].get('use_lr_schedule', False)),
        min_value_lr=float(configs['train'].get('min_value_lr', 1e-5)),
        train_epoch=int(configs['train']['total_iteration']),
        # guidance scale (optional, set after init)
        s={},
    )

    import functools
    marginal_prob_std = functools.partial(marginal_prob_std_fn_factory, device=device)

    # -- Diffusion score model ----------------------------------------------
    score_model = ScoreNetDex(
        input_dim=obs_dim + action_dim,
        output_dim=action_dim,
        marginal_prob_std=marginal_prob_std,
        args=args,
    ).to(device)

    actor_load_path = configs['diffusion'].get('actor_load_path', None)
    if actor_load_path:
        print(f"Loading pre-trained actor from {actor_load_path} ...")
        ckpt = torch.load(actor_load_path, map_location=device)
        score_model.load_state_dict(ckpt, strict=False)
        print("Actor loaded.")
    else:
        print("No actor_load_path -- running BC pretraining on mixed dataset ...")
        saved_path = pretrain_behavior(
            score_model=score_model,
            mixed_rb=mixed_rb,
            marginal_prob_std_fn=marginal_prob_std,
            configs=configs,
            device=device,
            obs_standardize=obs_std_flag,
        )
        configs['diffusion']['actor_load_path'] = saved_path
        print("BC pretraining done.")

    # -- Discriminator pre-training -----------------------------------------
    pretrain_steps = int(configs['train'].get('pretrain_steps', 100_000))
    batch_size     = int(configs['train']['batch_size'])
    pretrain_discriminators(
        critic=score_model.v[0],
        expert_rb=expert_rb,
        safe_rb=safe_rb,
        mixed_rb=mixed_rb,
        pretrain_steps=pretrain_steps,
        batch_size=batch_size,
        obs_standardize=obs_std_flag,
        device=device,
    )

    # -- Guidance scale -----------------------------------------------------
    guidance_scale = float(configs.get('guidance_scale', 1.0))
    score_model.v[0].guidance_scale = guidance_scale
    print(f"Guidance scale set to {guidance_scale}")

    # -- WandB --------------------------------------------------------------
    if configs.get('use_wandb', False):
        wandb.init(
            project=configs['wandb']['project'],
            entity=configs['wandb']['entity'],
            config=configs,
            settings=configs['wandb'].get('settings', {}),
        )

    # -- Main training ------------------------------------------------------
    print("Running Diffusion-DexDICE ...")
    run_dex_diffusion_DICE(
        configs=configs,
        score_model=score_model,
        expert_rb=expert_rb,
        safe_rb=safe_rb,
        mixed_rb=mixed_rb,
        init_obs_buf=init_obs_buf,
        env=env,
        obs_mean=obs_mean,
        obs_std=obs_std,
    )
    print("Finished.")


# -----------------------------------------------------------------------------
# Entry point  (same interface as train.py)
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid",    default=0,                      type=int,
                        help="process id (used as seed)")
    parser.add_argument("--config", default="./configs/dex_diffusion.yaml",
                        help="path to YAML config file")
    parser.add_argument("--guidance_scale", default=None, type=float,
                        help="override guidance scale (default: use config value)")
    parsed = parser.parse_args()

    configs = yaml.load(open(parsed.config, 'r'), Loader=yaml.FullLoader)
    configs['train']['seed'] = parsed.pid
    configs['pid'] = parsed.pid

    if parsed.guidance_scale is not None:
        configs['guidance_scale'] = parsed.guidance_scale

    # Unique save path per (env, guidance_scale, seed)
    env_short = configs['env_id']
    gs_tag = f"gs{configs.get('guidance_scale', 1.0)}"
    seed_tag = f"seed{parsed.pid}"
    configs['train']['save_policy_path'] = os.path.join(
        configs['train'].get('save_policy_path', './checkpoints/dex_diffusion'),
        env_short, gs_tag, seed_tag,
    )

    # Disable wandb telemetry to avoid git-related errors
    configs.setdefault('wandb', {}).setdefault('settings', {})
    configs['wandb']['settings'].update({
        'save_code':        False,
        'disable_git':      True,
        'disable_code':     True,
        'x_disable_stats':  True,
    })

    if torch.cuda.is_available():
        configs['device'] = 'cuda'
    else:
        configs['device'] = 'cpu'

    train(configs)
