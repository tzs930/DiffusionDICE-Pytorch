"""
DexDICE-guided Diffusion Policy (Diffusion-DexDICE)

Replaces DiffusionDICE's IQL-style advantage with DexDICE's DICE-based advantage:

    A(s, a) = r_disc(s,a) + λ · safe_indicator(s,a) + γ · ν(s') - ν(s)

where
  - r_disc  : log-ratio reward from expert discriminator
  - safe_indicator : 1 if safety-discriminator score > threshold
  - ν       : DICE value function (state → ℝ)
  - λ       : Lagrangian multiplier for safety constraint

The diffusion guidance weight network w_t is trained to fit
exp(A / (1+α)) (DexDICE policy weights) via the same stabilised
dual loss used in DiffusionDICE.
"""

import copy
import numpy as np
import torch
import torch.nn as nn
import wandb
from collections import defaultdict

from diffusion_DICE import dpm_solver_pytorch, schedule
from diffusion_DICE.model import (
    Critic_Guide,
    Dense,
    GaussianFourierProjection,
    GuidanceWt,
    Residual_Block,
    ScoreBase,
    SiLU,
    Squeeze,
    mlp,
    EXP_ADV_MAX,
    EXP_ADV_MIN,
)


# ---------------------------------------------------------------------------
# DexDICE Critic
# ---------------------------------------------------------------------------

class DexDICE_Critic(Critic_Guide):
    """
    DexDICE-style critic that provides DICE-based advantage guidance for
    the diffusion policy.

    Components
    ----------
    nu_network      : DICE value function  ν : S → ℝ
    disc_network    : expert discriminator D_E : S×A → [0,1]
    uc_disc_network : safety discriminator D_S : S×A → [0,1]
    lambda_         : Lagrangian multiplier (nn.Parameter)
    wt              : diffusion guidance weight network w_t
    """

    def __init__(self, adim: int, sdim: int, args) -> None:
        super().__init__(adim, sdim)
        self.device = args.device

        # ── Networks ───────────────────────────────────────────────────────
        self.nu_network = mlp([sdim, 256, 256, 1], squeeze_output=True).to(args.device)

        disc_in = sdim + adim
        self.disc_network = nn.Sequential(
            mlp([disc_in, 256, 256, 1]),
            nn.Sigmoid(),
            Squeeze(-1),
        ).to(args.device)

        self.uc_disc_network = nn.Sequential(
            mlp([disc_in, 256, 256, 1]),
            nn.Sigmoid(),
            Squeeze(-1),
        ).to(args.device)

        self.lambda_ = nn.Parameter(
            torch.tensor(float(getattr(args, "lambda_starts", 0.0)), device=args.device)
        )

        self.wt = GuidanceWt(adim, sdim, hidden_dim=args.hidden_dim).to(args.device)

        # ── Optimizers ─────────────────────────────────────────────────────
        self.nu_optimizer = torch.optim.Adam(
            self.nu_network.parameters(), lr=float(args.value_lr)
        )
        self.disc_optimizer = torch.optim.Adam(
            self.disc_network.parameters(), lr=float(getattr(args, "disc_lr", args.value_lr))
        )
        self.uc_disc_optimizer = torch.optim.Adam(
            self.uc_disc_network.parameters(), lr=float(getattr(args, "disc_lr", args.value_lr))
        )
        self.lambda_optimizer = torch.optim.Adam(
            [self.lambda_], lr=float(getattr(args, "lambda_lr", args.value_lr))
        )
        self.wt_optimizer = torch.optim.AdamW(
            self.wt.parameters(),
            lr=float(args.wt_lr),
            weight_decay=float(args.weight_decay),
        )

        # ── Hyper-parameters ───────────────────────────────────────────────
        self.gamma      = float(getattr(args, "gamma", 0.99))
        self.alpha      = float(args.alpha)
        self.M          = args.M

        self.disc_gp_weight    = float(getattr(args, "disc_gp_weight", 10.0))
        self.uc_disc_gp_weight = float(getattr(args, "uc_disc_gp_weight", 10.0))
        self.nu_gp_weight      = float(getattr(args, "nu_gp_weight", 10.0))

        self.disc_steps = int(getattr(args, "disc_steps", 1))
        self.prior_learning_during_train = bool(
            getattr(args, "prior_learning_during_train", True)
        )
        self.safe_quantile = float(getattr(args, "safe_quantile", 0.3))
        self.uncertainty_threshold_update_freq = int(
            getattr(args, "uncertainty_threshold_update_freq", 1000)
        )

        # r_disc: log(D/(1-D))  (GAIL-style reward)
        self.r_fn = lambda x: -torch.log(
            1.0 / (self.disc_network(x) + 1e-10) - 1.0 + 1e-10
        )

        self.uncertainty_threshold = 0.5   # updated after discriminator pretraining
        self.guidance_scale = 1.0
        self.train_step     = 0
        self.args           = args
        self.info           = defaultdict(list)

        # LR schedulers (optional)
        self.schedulers = []
        if getattr(args, "use_lr_schedule", False):
            from torch.optim.lr_scheduler import CosineAnnealingLR
            min_lr = float(getattr(args, "min_value_lr", 1e-5))
            T_max  = int(args.train_epoch)
            self.schedulers = [
                CosineAnnealingLR(self.nu_optimizer,  T_max=T_max, eta_min=min_lr),
                CosineAnnealingLR(self.disc_optimizer, T_max=T_max, eta_min=min_lr),
            ]

    # ── Guidance (called during DPM sampling) ──────────────────────────────

    def calculate_guidance(
        self, a: torch.Tensor, t: torch.Tensor, condition=None
    ) -> torch.Tensor:
        with torch.enable_grad():
            a.requires_grad_(True)
            W_t = self.wt(a, t, condition)
            guidance = self.guidance_scale * torch.autograd.grad(
                torch.sum(W_t), a
            )[0]
        return guidance.detach()

    # ── Discriminator update ───────────────────────────────────────────────

    def _update_disc_once(self, data: dict):
        """One gradient step for both expert and safety discriminators."""
        expert_s_a = torch.cat([data["expert_s"], data["expert_a"]], dim=-1)
        mixed_s_a  = torch.cat([data["mixed_s"],  data["mixed_a"]],  dim=-1)
        safe_s_a   = torch.cat([data["safe_s"],   data["safe_a"]],   dim=-1)

        # Expert discriminator
        self.disc_optimizer.zero_grad()
        loss_d = (
            -torch.log(self.disc_network(expert_s_a) + 1e-10).mean()
            - torch.log(1.0 - self.disc_network(mixed_s_a) + 1e-10).mean()
        )
        if self.disc_gp_weight > 0:
            loss_d = loss_d + self.disc_gp_weight * self._gradient_penalty(
                self.disc_network, expert_s_a, mixed_s_a
            )
        loss_d.backward()
        self.disc_optimizer.step()

        # Safety discriminator
        self.uc_disc_optimizer.zero_grad()
        loss_uc = (
            -torch.log(self.uc_disc_network(safe_s_a) + 1e-10).mean()
            - torch.log(1.0 - self.uc_disc_network(mixed_s_a) + 1e-10).mean()
        )
        if self.uc_disc_gp_weight > 0:
            loss_uc = loss_uc + self.uc_disc_gp_weight * self._gradient_penalty(
                self.uc_disc_network, safe_s_a, mixed_s_a
            )
        loss_uc.backward()
        self.uc_disc_optimizer.step()

        return loss_d.item(), loss_uc.item()

    def _gradient_penalty(
        self,
        network: nn.Module,
        x1: torch.Tensor,
        x2: torch.Tensor,
    ) -> torch.Tensor:
        """WGAN-GP gradient penalty between interpolated samples."""
        bz = min(x1.size(0), x2.size(0))
        x1, x2 = x1[:bz], x2[:bz]
        alpha = torch.rand(bz, 1, device=self.device).expand_as(x1)
        interp = (alpha * x1 + (1.0 - alpha) * x2).detach().requires_grad_(True)
        out = network(interp)
        grads = torch.autograd.grad(
            outputs=out,
            inputs=interp,
            grad_outputs=torch.ones_like(out),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        grads = grads.view(bz, -1)
        return ((grads.norm(2, dim=1) - 1.0) ** 2).mean()

    # ── Core update: ν and λ ───────────────────────────────────────────────

    def update_v0(self, data: dict):
        """
        Update DICE value function ν and safety Lagrangian λ.

        Objective (from DexDICE):
          min_{ν,λ}  (1-γ)·E[ν(s₀)]  +  (1+α)·logsumexp(A/(1+α))  -  λ
          where  A = r_disc + λ·safe_ind + γ·ν(s') - ν(s)
        """
        if self.prior_learning_during_train:
            for _ in range(self.disc_steps):
                self._update_disc_once(data)

        mixed_s   = data["mixed_s"]
        mixed_a   = data["mixed_a"]
        mixed_s_  = data["mixed_s_"]
        init_s    = data["init_s"]

        mixed_s_a = torch.cat([mixed_s, mixed_a], dim=-1)

        # Reward from expert discriminator (allows gradients into disc for now;
        # those are irrelevant since disc_optimizer won't step here)
        mixed_r = self.r_fn(mixed_s_a)

        # Safety indicator (binary, no gradient needed)
        with torch.no_grad():
            mixed_safe_indicator = (
                self.uc_disc_network(mixed_s_a) > self.uncertainty_threshold
            ).float()

        init_nu        = self.nu_network(init_s)
        mixed_nu       = self.nu_network(mixed_s)
        mixed_nu_prime = self.nu_network(mixed_s_)

        # DexDICE advantage (λ not detached → gradient flows to λ optimizer)
        mixed_adv = (
            mixed_r
            + self.lambda_ * mixed_safe_indicator
            + self.gamma * mixed_nu_prime
            - mixed_nu
        )

        # ─ ν loss (DICE primal objective) ──
        nu_loss0 = (1.0 - self.gamma) * init_nu.mean()
        nu_loss1 = (1.0 + self.alpha) * torch.logsumexp(
            mixed_adv / (1.0 + self.alpha), dim=0
        )
        nu_loss = nu_loss0 + nu_loss1 - self.lambda_

        if self.nu_gp_weight > 0:
            perm = torch.randperm(mixed_s.size(0), device=self.device)
            nu_loss = nu_loss + self.nu_gp_weight * self._gradient_penalty(
                self.nu_network, mixed_s, mixed_s[perm]
            )

        # ── Update ν (minimise DICE primal) ──
        self.nu_optimizer.zero_grad()
        nu_loss.backward()
        self.nu_optimizer.step()

        # ── Update λ (maximise DICE primal → gradient ascent) ──
        # Recompute advantage without graph (λ gradient only)
        with torch.no_grad():
            mixed_s_a_det = torch.cat([mixed_s, mixed_a], dim=-1)
            mixed_r_det   = self.r_fn(mixed_s_a_det)
            safe_ind_det  = (
                self.uc_disc_network(mixed_s_a_det) > self.uncertainty_threshold
            ).float()
            nu_s_det   = self.nu_network(mixed_s)
            nu_sp_det  = self.nu_network(mixed_s_)
            
        adv_for_lambda = (
            mixed_r_det
            + self.lambda_ * safe_ind_det
            + self.gamma * nu_sp_det
            - nu_s_det
        )
        # Gradient ascent on L = (1-γ)E[ν(s₀)] + (1+α)·log-mean-exp(A/(1+α)) - λ
        # ⇒ minimise -L w.r.t. λ
        lambda_loss = -(
            (1.0 + self.alpha)
            * torch.logsumexp(adv_for_lambda / (1.0 + self.alpha), dim=0)
            - torch.log(torch.tensor(float(mixed_s.size(0)), device=self.device))
            * (1.0 + self.alpha)
            - self.lambda_
        )
        self.lambda_optimizer.zero_grad()
        lambda_loss.backward()
        self.lambda_optimizer.step()

        # Periodically refresh the uncertainty threshold
        self.train_step += 1
        if (
            self.prior_learning_during_train
            and self.train_step % self.uncertainty_threshold_update_freq == 0
        ):
            safe_s_a = torch.cat([data["safe_s"], data["safe_a"]], dim=-1)
            with torch.no_grad():
                scores = self.uc_disc_network(safe_s_a).cpu().numpy()
            self.uncertainty_threshold = float(
                np.quantile(scores, self.safe_quantile)
            )

        # Logging
        self.info["nu_loss"].append(nu_loss.item())
        self.info["lambda"].append(self.lambda_.item())
        if self.train_step % 1000 == 0:
            wandb.log(
                {
                    "nu_loss": np.mean(self.info["nu_loss"]),
                    "lambda":  np.mean(self.info["lambda"]),
                },
                step=self.train_step,
            )
            self.info["nu_loss"].clear()
            self.info["lambda"].clear()

    # ── Core update: guidance weight network w_t ───────────────────────────

    def update_wt(self, data: dict) -> float:
        """
        Fit w_t to DexDICE advantage weights using the same piecewise
        f-divergence formula and stabilised dual loss as DiffusionDICE.

        The piecewise weight  w(x) = x/2+1 if x≥0, exp(x) if x<0
        avoids the extreme peakiness of pure softmax weights and matches
        the dual-loss numerics that DiffusionDICE was designed for.
        """
        mixed_s  = data["mixed_s"]
        mixed_a  = data["mixed_a"]
        mixed_s_ = data["mixed_s_"]

        # Compute DexDICE advantage, then map to piecewise weights
        with torch.no_grad():
            mixed_s_a = torch.cat([mixed_s, mixed_a], dim=-1)
            mixed_r   = self.r_fn(mixed_s_a)
            safe_ind  = (
                self.uc_disc_network(mixed_s_a) > self.uncertainty_threshold
            ).float()
            mixed_nu       = self.nu_network(mixed_s)
            mixed_nu_prime = self.nu_network(mixed_s_)
            mixed_adv = (
                mixed_r
                + self.lambda_.detach() * safe_ind
                + self.gamma * mixed_nu_prime
                - mixed_nu
            )
            # Piecewise f-divergence weight (same as DiffusionDICE's
            # SDICE_Critic.independent_clip_dual_loss):
            #   positive advantage → linear growth  (bounded)
            #   negative advantage → exponential decay (bounded < 1)
            pi_residual = mixed_adv / (1.0 + self.alpha)                    # (bz,)
            weight = torch.where(
                pi_residual >= 0,
                pi_residual / 2.0 + 1.0,
                torch.exp(pi_residual),
            )
            weight = torch.clamp(weight, min=EXP_ADV_MIN, max=EXP_ADV_MAX)  # (bz,)

        # ─ Perturb actions and predict energy ──
        bz = mixed_a.size(0)
        fake_a = mixed_a.unsqueeze(1).expand(bz, self.M, mixed_a.size(1))  # (bz,M,A)

        random_t = (
            torch.rand((bz,), device=self.device) * (1.0 - 1e-3) + 1e-3
        ).unsqueeze(1).expand(bz, self.M)  # (bz,M)

        z = torch.randn_like(fake_a)
        alpha_t, std = schedule.marginal_prob_std(random_t)
        perturbed_a = fake_a * alpha_t[..., None] + z * std[..., None]

        s_expanded  = mixed_s.unsqueeze(1).expand(bz, self.M, mixed_s.size(1))  # (bz,M,S)
        pred_energy = self.wt(perturbed_a, random_t, s_expanded)               # (bz,M)

        # Expand weight to match energy shape: same weight for all M noisy copies
        w_exp = weight.unsqueeze(1).expand_as(pred_energy)  # (bz,M)

        dual_loss = self._clip_normalize_dual_loss(w_exp, pred_energy)

        self.wt_optimizer.zero_grad(set_to_none=True)
        dual_loss.backward()
        self.wt_optimizer.step()

        self.info["energy_mean"].append(pred_energy.mean().item())
        if self.train_step % 1000 == 0:
            wandb.log(
                {"energy_mean": np.mean(self.info["energy_mean"])},
                step=self.train_step,
            )
            self.info["energy_mean"].clear()

        return float(dual_loss.detach().cpu())

    def _clip_normalize_dual_loss(
        self, weight: torch.Tensor, energy: torch.Tensor
    ) -> torch.Tensor:
        """Numerically stable dual loss from DiffusionDICE."""
        clipped_target = torch.minimum(
            torch.zeros_like(energy), energy + 80.0
        ).detach()
        sp_term  = clipped_target - energy
        max_sp   = torch.max(sp_term)
        max_sp   = torch.where(
            max_sp < -1.0,
            torch.tensor(-1.0, device=self.device),
            max_sp,
        ).detach()
        return torch.mean(
            weight * torch.exp(sp_term - max_sp) + torch.exp(-max_sp) * energy
        )

    # ── Action scoring for inference ────────────────────────────────────────

    def score_actions(
        self, states: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """
        Scoring function for filtering candidate actions at inference time.
        Uses immediate reward + safety bonus: r_disc + λ · safe_indicator.
        """
        with torch.no_grad():
            s_a    = torch.cat([states, actions], dim=-1)
            r_disc = self.r_fn(s_a)
            safe   = (
                self.uc_disc_network(s_a) > self.uncertainty_threshold
            ).float()
        return r_disc + self.lambda_.detach() * safe

    # ── Discriminator pre-training ──────────────────────────────────────────

    def pretrain_discriminators(
        self,
        expert_s:  torch.Tensor,
        expert_a:  torch.Tensor,
        safe_s:    torch.Tensor,
        safe_a:    torch.Tensor,
        mixed_s:   torch.Tensor,
        mixed_a:   torch.Tensor,
        pretrain_steps: int = 10_000,
        batch_size: int = 256,
    ):
        """
        Warm-start both discriminators before the main training loop,
        then initialise the uncertainty threshold from the safe dataset.
        """
        n_mixed  = mixed_s.size(0)
        n_expert = expert_s.size(0)
        n_safe   = safe_s.size(0)

        print(f"Pre-training discriminators for {pretrain_steps} steps ...")
        for step in range(pretrain_steps + 1):
            mid = torch.randint(n_mixed,  (batch_size,), device=self.device)
            eid = torch.randint(n_expert, (batch_size,), device=self.device)
            sid = torch.randint(n_safe,   (batch_size,), device=self.device)
            data = {
                "expert_s": expert_s[eid], "expert_a": expert_a[eid],
                "safe_s":   safe_s[sid],   "safe_a":   safe_a[sid],
                "mixed_s":  mixed_s[mid],  "mixed_a":  mixed_a[mid],
            }
            ld, luc = self._update_disc_once(data)
            if step % 2000 == 0:
                print(
                    f"  pretrain {step:6d}: disc_loss={ld:.4f}  uc_disc_loss={luc:.4f}"
                )

        # Initialise uncertainty threshold from the full safe dataset
        safe_s_a = torch.cat([safe_s, safe_a], dim=-1)
        with torch.no_grad():
            scores = self.uc_disc_network(safe_s_a).cpu().numpy()
        self.uncertainty_threshold = float(np.quantile(scores, self.safe_quantile))
        print(f"  Uncertainty threshold initialised to {self.uncertainty_threshold:.4f}")


# ---------------------------------------------------------------------------
# ScoreNet with DexDICE critic
# ---------------------------------------------------------------------------

class ScoreNetDex(nn.Module):
    """
    Diffusion score network (same U-Net architecture as ScoreNet) but using
    DexDICE_Critic as the guidance module instead of SDICE_Critic.

    The DPM-Solver guidance uses w_t fitted to DexDICE advantage weights.
    At inference, candidate actions are scored by r_disc + λ·safe_indicator.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        marginal_prob_std,
        embed_dim: int = 32,
        args=None,
    ) -> None:
        super().__init__()
        self.output_dim       = output_dim
        self.device           = args.device
        self.marginal_prob_std = marginal_prob_std
        self.args             = args
        self.inference_sample = args.inference_sample

        # DPM-Solver setup
        self.embed = nn.Sequential(
            GaussianFourierProjection(embed_dim=embed_dim),
            nn.Linear(embed_dim, embed_dim),
        )
        self.noise_schedule = dpm_solver_pytorch.NoiseScheduleVP(schedule="linear")
        self.dpm_solver = dpm_solver_pytorch.DPM_Solver(
            self._forward_dpm_wrapper,
            self.noise_schedule,
            predict_x0=True,
        )
        self.condition = None  # set during select_actions

        # DexDICE critic (guidance + value)
        self.v = [DexDICE_Critic(
            adim=output_dim,
            sdim=input_dim - output_dim,
            args=args,
        )]

        # ─── U-Net score network (identical to ScoreNet) ───────────────────
        sdim = input_dim - output_dim
        self.act = lambda x: x * torch.sigmoid(x)
        self.pre_sort_condition = nn.Sequential(Dense(sdim, 32), SiLU())
        self.sort_t = nn.Sequential(
            nn.Linear(64, 128), SiLU(), nn.Linear(128, 128),
        )
        self.down_block1 = Residual_Block(output_dim, 512)
        self.down_block2 = Residual_Block(512, 256)
        self.down_block3 = Residual_Block(256, 128)
        self.middle1     = Residual_Block(128, 128)
        self.up_block3   = Residual_Block(256, 256)
        self.up_block2   = Residual_Block(512, 512)
        self.last        = nn.Linear(1024, output_dim)

    # ── Forward (score prediction) ──────────────────────────────────────────

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor = None,
    ) -> torch.Tensor:
        embed = self.embed(t)
        if condition is None:
            if self.condition.shape[0] == x.shape[0]:
                condition = self.condition
            else:
                condition = self.condition.expand(x.shape[0], -1)
        embed = torch.cat([self.pre_sort_condition(condition), embed], dim=-1)
        embed = self.sort_t(embed)
        d1 = self.down_block1(x, embed)
        d2 = self.down_block2(d1, embed)
        d3 = self.down_block3(d2, embed)
        u3 = self.middle1(d3, embed)
        u2 = self.up_block3(torch.cat([d3, u3], dim=-1), embed)
        u1 = self.up_block2(torch.cat([d2, u2], dim=-1), embed)
        u0 = torch.cat([d1, u1], dim=-1)
        h  = self.last(u0)
        return h / self.marginal_prob_std(t)[1][..., None]

    def _forward_dpm_wrapper(
        self, x: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        score    = self(x, t)
        guidance = self.v[0].calculate_guidance(x, t, self.condition)
        return -(score + guidance) * self.marginal_prob_std(t)[1][..., None]

    # ── DPM sampling helper ──────────────────────────────────────────────────

    def _dpm_sample(self, dim: int, batch_size: int, **kwargs) -> np.ndarray:
        with torch.no_grad():
            init_x = torch.randn(batch_size, dim, device=self.device)
            return self.dpm_solver.sample(init_x, **kwargs).cpu().numpy()

    # ── Action selection ────────────────────────────────────────────────────

    def select_actions(
        self, states, diffusion_steps: int = 15
    ):
        """
        Generate actions via guided diffusion.
        If inference_sample > 1, score candidates by r_disc + λ·safe_indicator
        and return the highest-scoring action per state.
        """
        self.eval()
        with torch.no_grad():
            states_t = torch.FloatTensor(states).to(self.device)
            multiple_input = states_t.dim() > 1

            if self.inference_sample > 1:
                states_rep = states_t.repeat_interleave(self.inference_sample, dim=0)
            else:
                states_rep = states_t

            num_states = states_t.shape[0]
            self.condition = states_rep

            raw = self._dpm_sample(
                self.output_dim,
                batch_size=states_rep.shape[0],
                steps=diffusion_steps,
                order=2,
            )
            actions = raw.reshape(states_rep.shape[0], self.output_dim).copy()

            if self.inference_sample > 1:
                actions_t = torch.tensor(actions, device=self.device)
                # Score by immediate DexDICE criterion
                scores = self.v[0].score_actions(states_rep, actions_t)  # (bz_total,)
                scores = scores.reshape(num_states, self.inference_sample)
                best_idx = torch.argmax(scores, dim=-1)                   # (num_states,)
                actions = actions.reshape(
                    num_states, self.inference_sample, self.output_dim
                )

            self.condition = None

        if self.inference_sample > 1:
            out = (
                [actions[i, best_idx[i]] for i in range(num_states)]
                if multiple_input
                else actions[0, best_idx[0]]
            )
        else:
            out = (
                [actions[i] for i in range(num_states)]
                if multiple_input
                else actions[0]
            )

        self.train()
        return out
