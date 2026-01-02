# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
CDPO (Curriculum Dynamic Preference Optimization) Trainer with Ray-based single controller.
This trainer implements curriculum learning for process rewards and dynamic preference weighting for PPA rewards.
"""

import uuid
from collections import defaultdict
from copy import deepcopy
from pprint import pprint

import numpy as np
import torch
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, get_adv_estimator_fn
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    reduce_metrics,
)
from verl.trainer.ppo.ray_trainer import (
    AdvantageEstimator,
    RayPPOTrainer,
    apply_kl_penalty,
    compute_response_mask,
)
from verl.utils.profiler import marked_timer


# Define reward names and their indices
REWARD_NAMES = [
    "format_reward",      # 0 - process reward
    "function_reward",    # 1 - function reward (fixed weight)
    "syntax_reward",      # 2 - process reward
    "synth_reward",       # 3 - process reward
    "power_reward",       # 4 - PPA reward
    "area_reward",        # 5 - PPA reward
    "delay_reward",       # 6 - PPA reward
]

# Indices for different reward types
PROCESS_REWARD_INDICES = [0, 2, 3]  # format, syntax, synth
FUNCTION_REWARD_INDEX = 1           # function
PPA_REWARD_INDICES = [4, 5, 6]      # power, area, delay


class RayCDPOTrainer(RayPPOTrainer):
    """
    CDPO Trainer that implements:
    1. Curriculum learning for process rewards (format, syntax, synth)
    2. Fixed weight for function reward
    3. Dynamic preference weighting for PPA rewards using prefer_vector
    
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Initialize curriculum weights for process rewards
        # Keys: format_reward, syntax_reward, synth_reward
        self.process_reward_weights = {
            "format_reward": 1.0,
            "syntax_reward": 1.0,
            "synth_reward": 1.0,
        }
        
        # EMA coefficient for curriculum learning (beta in formula 4)
        self.ema_beta = self.config.algorithm.get("cdpo_ema_beta", 0.9)
        
        # Fixed weight for function reward
        self.function_reward_weight = self.config.algorithm.get("cdpo_function_weight", 1.0)
        
    def _update_curriculum_weights(self, reward_extra_info: dict, batch_size: int) -> dict:
        """
        Update process reward weights using curriculum learning.
        
        Formula (2): mean_reward = (1 / (B * G)) * sum of rewards
        Formula (3): alpha_hat = max(0, 1 - mean_reward)
        Formula (4): alpha = beta * alpha_old + (1 - beta) * alpha_hat
        
        Args:
            reward_extra_info: dict containing individual rewards as lists
            batch_size: number of samples in the batch
            
        Returns:
            Updated process reward weights dict
        """
        for reward_name in ["format_reward", "syntax_reward", "synth_reward"]:
            rewards = reward_extra_info.get(reward_name, [])
            if len(rewards) == 0:
                continue
            
            # Formula (2): Calculate mean reward
            mean_reward = np.mean(rewards)
            
            # Formula (3): Calculate instantaneous curriculum signal
            alpha_hat = max(0.0, 1.0 - mean_reward)
            
            # Formula (4): Update weight using EMA
            alpha_old = self.process_reward_weights[reward_name]
            alpha_new = self.ema_beta * alpha_old + (1.0 - self.ema_beta) * alpha_hat
            self.process_reward_weights[reward_name] = alpha_new
            
        return self.process_reward_weights
    
    def _build_multi_reward_tensor(
        self, 
        token_level_scores: torch.Tensor,
        reward_extra_info: dict,
        batch_size: int,
    ) -> torch.Tensor:
        """
        Build multi-dimensional reward tensor from individual rewards.
        
        Args:
            token_level_scores: Original reward tensor (bs, response_length) 
                               used to find reward positions
            reward_extra_info: dict containing individual rewards as lists
            batch_size: number of samples
            
        Returns:
            Multi-reward tensor of shape (bs, response_length, num_rewards)
        """
        response_length = token_level_scores.shape[1]
        num_rewards = len(REWARD_NAMES)
        
        # Initialize multi-reward tensor
        multi_reward_tensor = torch.zeros(
            batch_size, response_length, num_rewards,
            dtype=token_level_scores.dtype,
            device=token_level_scores.device
        )
        
        # Find the position where reward is placed (last valid token position)
        # The original reward is placed at token_level_scores[i, valid_response_length - 1]
        # We can find this by looking for non-zero values
        for i in range(batch_size):
            # Find non-zero position in the original reward tensor
            non_zero_mask = token_level_scores[i] != 0
            if non_zero_mask.any():
                pos = non_zero_mask.nonzero(as_tuple=True)[0][-1].item()
            else:
                # Fallback: use the last position
                pos = response_length - 1
            
            # Place each individual reward at the same position
            for j, reward_name in enumerate(REWARD_NAMES):
                if reward_name in reward_extra_info and i < len(reward_extra_info[reward_name]):
                    reward_val = reward_extra_info[reward_name][i]
                    if isinstance(reward_val, (int, float)):
                        multi_reward_tensor[i, pos, j] = float(reward_val)
        
        return multi_reward_tensor
    
    def _build_weight_tensor(
        self,
        batch_size: int,
        prefer_vectors: np.ndarray,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        Build per-sample weight tensor for CDPO advantage computation.
        
        The weight tensor combines:
        - Process rewards (format, syntax, synth): curriculum weights (same for all samples)
        - Function reward: fixed weight (same for all samples)  
        - PPA rewards (power, area, delay): per-sample prefer_vector weights
        
        Args:
            batch_size: number of samples
            prefer_vectors: array of prefer vectors, shape (bs, 3) for power, area, delay
            device: torch device
            dtype: torch dtype
            
        Returns:
            Weight tensor of shape (bs, num_rewards)
        """
        num_rewards = len(REWARD_NAMES)
        weight_tensor = torch.zeros(batch_size, num_rewards, device=device, dtype=dtype)
        
        # Set process reward weights (curriculum learning, same for all samples)
        for idx, reward_name in zip(PROCESS_REWARD_INDICES, ["format_reward", "syntax_reward", "synth_reward"]):
            weight_tensor[:, idx] = self.process_reward_weights[reward_name]
        
        # Set function reward weight (fixed, same for all samples)
        weight_tensor[:, FUNCTION_REWARD_INDEX] = self.function_reward_weight
        
        # Set PPA reward weights (per-sample from prefer_vector)
        # prefer_vector order: [power, area, delay]
        for i in range(batch_size):
            if i < len(prefer_vectors) and prefer_vectors[i] is not None:
                pv = prefer_vectors[i]
                if isinstance(pv, (list, np.ndarray)) and len(pv) >= 3:
                    weight_tensor[i, PPA_REWARD_INDICES[0]] = float(pv[0])  # power
                    weight_tensor[i, PPA_REWARD_INDICES[1]] = float(pv[1])  # area
                    weight_tensor[i, PPA_REWARD_INDICES[2]] = float(pv[2])  # delay
                else:
                    # Default equal weights if prefer_vector is invalid
                    weight_tensor[i, PPA_REWARD_INDICES[0]] = 1.0 / 3.0
                    weight_tensor[i, PPA_REWARD_INDICES[1]] = 1.0 / 3.0
                    weight_tensor[i, PPA_REWARD_INDICES[2]] = 1.0 / 3.0
            else:
                # Default equal weights
                weight_tensor[i, PPA_REWARD_INDICES[0]] = 1.0 / 3.0
                weight_tensor[i, PPA_REWARD_INDICES[1]] = 1.0 / 3.0
                weight_tensor[i, PPA_REWARD_INDICES[2]] = 1.0 / 3.0
        
        return weight_tensor

    def _compute_cdpo_advantage(self, batch: DataProto) -> DataProto:
        """
        Compute advantages using CDPO algorithm.
        
        Args:
            batch: DataProto containing token_level_rewards_multi and other necessary data
            
        Returns:
            Updated batch with advantages and returns
        """
        token_level_rewards = batch.batch["token_level_rewards_multi"]  # (bs, seq_len, num_rewards)
        response_mask = batch.batch["response_mask"]  # (bs, seq_len)
        index = batch.non_tensor_batch.get("uid", np.arange(len(batch)))
        weight = batch.batch["cdpo_weights"]  # (bs, num_rewards)
        
        norm_adv_by_std = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
        
        # Get the CDPO advantage estimator function
        adv_fn = get_adv_estimator_fn(AdvantageEstimator.CDPO)
        
        advantages, returns = adv_fn(
            token_level_rewards=token_level_rewards,
            response_mask=response_mask,
            index=index,
            weight=weight,
            epsilon=1e-6,
            norm_adv_by_std_in_grpo=norm_adv_by_std,
            config=self.config.algorithm,
        )
        
        batch.batch["advantages"] = advantages
        batch.batch["returns"] = returns
        
        return batch

    def fit(self):
        """
        The training loop of CDPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        timing_raw = defaultdict(float)
        batch = None
        num_prompt_in_batch = 0
        num_gen_batches = 0
        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}

                do_profile = (
                    self.global_steps in self.config.trainer.profile_steps
                    if self.config.trainer.profile_steps is not None
                    else False
                )
                with marked_timer("start_profile", timing_raw):
                    if do_profile:
                        self.actor_rollout_wg.start_profile(role="e2e", profile_step=self.global_steps)
                        if self.use_reference_policy:
                            self.ref_policy_wg.start_profile()
                        if self.use_critic:
                            self.critic_wg.start_profile()
                        if self.use_rm:
                            self.rm_wg.start_profile()

                new_batch: DataProto = DataProto.from_single_dict(batch_dict)
                num_gen_batches += 1
                # pop those keys for generation
                if "multi_modal_data" in new_batch.non_tensor_batch.keys():
                    gen_batch = new_batch.pop(
                        batch_keys=["input_ids", "attention_mask", "position_ids"],
                        non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data"],
                    )
                else:
                    gen_batch = new_batch.pop(
                        batch_keys=["input_ids", "attention_mask", "position_ids"],
                        non_tensor_batch_keys=["raw_prompt_ids"],
                    )
                gen_batch = gen_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)

                is_last_step = self.global_steps >= self.total_training_steps

                with marked_timer("step", timing_raw):
                    # generate a batch
                    with marked_timer("gen", timing_raw, "red"):
                        gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with marked_timer("gen_max", timing_raw, "red"):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                            new_batch = new_batch.union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(new_batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            new_batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                            new_batch.batch["reward_baselines"] = reward_baseline_tensor

                            del gen_baseline_batch, gen_baseline_output

                    new_batch.non_tensor_batch["uid"] = np.array(
                        [str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object
                    )
                    # repeat to align with repeated responses in rollout
                    new_batch = new_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    new_batch = new_batch.union(gen_batch_output)

                    with marked_timer("reward", timing_raw, "yellow"):
                        # compute scores. Support both model and function-based.
                        # We first compute the scores using reward model. Then, we call reward_fn to combine
                        # the results from reward model and rule-based results.
                        if self.use_rm:
                            # we first compute reward model score
                            reward_tensor = self.rm_wg.compute_rm_score(new_batch)
                            new_batch = new_batch.union(reward_tensor)

                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        try:
                            reward_result = self.reward_fn(new_batch, return_dict=True)
                            reward_tensor = reward_result["reward_tensor"]
                            reward_extra_infos_dict = reward_result.get("reward_extra_info", {})
                        except Exception as e:
                            print(f"Error in reward_fn: {e}")
                            reward_tensor = self.reward_fn(new_batch)
                            reward_extra_infos_dict = {}

                        # Store original combined reward for backward compatibility
                        new_batch.batch["token_level_scores"] = reward_tensor

                        # === CDPO: Build multi-dimensional reward tensor ===
                        # This is done during collection phase so it gets filtered properly
                        batch_size = len(new_batch.batch["responses"])
                        multi_reward_tensor = self._build_multi_reward_tensor(
                            token_level_scores=reward_tensor,
                            reward_extra_info=reward_extra_infos_dict,
                            batch_size=batch_size,
                        )
                        new_batch.batch["token_level_rewards_multi"] = multi_reward_tensor

                        # NOTE: We do NOT update curriculum weights here!
                        # Curriculum weights will be updated after the full batch is collected,
                        # because the filter mechanism may require multiple generation batches.

                        # Store reward_extra_info in non_tensor_batch for later use
                        if reward_extra_infos_dict:
                            new_batch.non_tensor_batch.update(
                                {k: np.array(v) for k, v in reward_extra_infos_dict.items()}
                            )

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            new_batch, kl_metrics = apply_kl_penalty(
                                new_batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(
                                kl_metrics
                            )  # TODO: This will be cleared if we use multiple genenration batches
                        else:
                            new_batch.batch["token_level_rewards"] = new_batch.batch["token_level_scores"]

                    if not self.config.algorithm.filter_groups.enable:
                        batch = new_batch
                    else:  # NOTE: When prompts after filtering is less than train batch size,
                        # we skip to the next generation batch
                        metric_name = self.config.algorithm.filter_groups.metric
                        if metric_name == "seq_final_reward":
                            # Turn to numpy for easier filtering
                            new_batch.non_tensor_batch["seq_final_reward"] = (
                                new_batch.batch["token_level_rewards"].sum(dim=-1).numpy()
                            )
                        elif metric_name == "seq_reward":
                            new_batch.non_tensor_batch["seq_reward"] = (
                                new_batch.batch["token_level_scores"].sum(dim=-1).numpy()
                            )

                        # Collect the sequence reward for each trajectory
                        prompt_uid2metric_vals = defaultdict(list)
                        for uid, metric_val in zip(
                            new_batch.non_tensor_batch["uid"], new_batch.non_tensor_batch[metric_name], strict=True
                        ):
                            prompt_uid2metric_vals[uid].append(metric_val)

                        prompt_uid2metric_std = {}
                        for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                            prompt_uid2metric_std[prompt_uid] = np.std(metric_vals)

                        kept_prompt_uids = [
                            uid
                            for uid, std in prompt_uid2metric_std.items()
                            if std > 0 or len(prompt_uid2metric_vals[uid]) == 1
                        ]
                        num_prompt_in_batch += len(kept_prompt_uids)

                        kept_traj_idxs = []
                        for idx, traj_from_prompt_uid in enumerate(new_batch.non_tensor_batch["uid"]):
                            if traj_from_prompt_uid in kept_prompt_uids:
                                kept_traj_idxs.append(idx)

                        new_batch = new_batch[kept_traj_idxs]
                        batch = new_batch if batch is None else DataProto.concat([batch, new_batch])

                        prompt_bsz = self.config.data.train_batch_size
                        if num_prompt_in_batch < prompt_bsz:
                            print(f"{num_prompt_in_batch=} < {prompt_bsz=}")
                            max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
                            if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
                                print(f"{num_gen_batches=}. Keep generating...")
                                progress_bar.update(1)
                                continue
                            else:
                                raise ValueError(
                                    f"{num_gen_batches=} >= {max_num_gen_batches=}."
                                    + " Generated too many. Please check if your data are too difficult."
                                    + " You could also try set max_num_gen_batches=0 to enable endless trials."
                                )
                        else:
                            # Align the batch
                            traj_bsz = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
                            batch = batch[:traj_bsz]

                    # === Updating ===

                    # === CDPO: Now that we have a complete batch, update curriculum weights ===
                    # Extract reward info from the complete batch's non_tensor_batch
                    complete_batch_size = len(batch.batch["responses"])
                    complete_reward_extra_info = {}
                    for reward_name in REWARD_NAMES:
                        if reward_name in batch.non_tensor_batch:
                            complete_reward_extra_info[reward_name] = batch.non_tensor_batch[reward_name]
                    
                    # Update curriculum weights based on the complete batch
                    self._update_curriculum_weights(complete_reward_extra_info, complete_batch_size)
                    
                    # Log curriculum weights
                    for name, weight in self.process_reward_weights.items():
                        metrics[f"cdpo/curriculum_{name}"] = weight
                    
                    # === CDPO: Build per-sample weight tensor with updated curriculum weights ===
                    prefer_vectors = batch.non_tensor_batch.get("preference_vector", [None] * complete_batch_size)
                    cdpo_weights = self._build_weight_tensor(
                        batch_size=complete_batch_size,
                        prefer_vectors=prefer_vectors,
                        device=batch.batch["token_level_rewards_multi"].device,
                        dtype=batch.batch["token_level_rewards_multi"].dtype,
                    )
                    batch.batch["cdpo_weights"] = cdpo_weights

                    batch.batch["response_mask"] = compute_response_mask(batch)

                    # Balance the number of valid tokens across DP ranks.
                    # NOTE: This usually changes the order of data in the `batch`,
                    # which won't affect the advantage calculation (since it's based on uid),
                    # but might affect the loss calculation (due to the change of mini-batching).
                    # TODO: Decouple the DP balancing and mini-batching.
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    # recompute old_log_probs
                    with marked_timer("old_log_prob", timing_raw, "blue"):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with marked_timer("ref", timing_raw, "olive"):
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with marked_timer("values", timing_raw, "cyan"):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with marked_timer("adv", timing_raw, "brown"):
                        # === CDPO: Compute advantages using CDPO algorithm ===
                        batch = self._compute_cdpo_advantage(batch)

                    # update critic
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, "pink"):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with marked_timer("update_actor", timing_raw, "red"):
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # validate
                    if (
                        self.val_reward_fn is not None
                        and self.config.trainer.test_freq > 0
                        and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                    ):
                        with marked_timer("testing", timing_raw, "green"):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (
                        is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                    ):
                        with marked_timer("save_checkpoint", timing_raw, "green"):
                            self._save_checkpoint()

                with marked_timer("stop_profile", timing_raw):
                    if do_profile:
                        self.actor_rollout_wg.stop_profile()
                        if self.use_reference_policy:
                            self.ref_policy_wg.stop_profile()
                        if self.use_critic:
                            self.critic_wg.stop_profile()
                        if self.use_rm:
                            self.rm_wg.stop_profile()

                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                timing_raw = defaultdict(float)  # clear timing

                metrics["train/num_gen_batches"] = num_gen_batches
                batch = None
                num_prompt_in_batch = 0
                num_gen_batches = 0

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                progress_bar.update(1)
                self.global_steps += 1
