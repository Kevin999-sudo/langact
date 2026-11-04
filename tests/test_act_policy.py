import numpy as np
import torch

from langact.eval.policy_eval import load_policy
from langact.policies.act_policy import ACTConfig, ACTPolicy, HistoryPolicyWrapper, TemporalEnsemblePolicy
from langact.policies.text_encoder import TextVocabulary


def _tiny_act(chunk_size: int = 4) -> ACTPolicy:
    torch.manual_seed(0)
    return ACTPolicy(
        ACTConfig(
            obs_dim=25,
            vocab_size=8,
            action_dim=4,
            text_dim=16,
            chunk_size=chunk_size,
            d_model=32,
            nhead=4,
            num_encoder_layers=1,
            num_decoder_layers=1,
            dim_feedforward=64,
        )
    )


def test_act_policy_predicts_action_chunks():
    policy = _tiny_act(chunk_size=4)
    obs = torch.zeros((2, 25))
    text = torch.zeros((2, 8))
    text[:, 0] = 1.0
    goal = torch.zeros((2, 3))
    prev_action = torch.zeros((2, 4))

    mean, std = policy(obs, text, goal, prev_action)
    assert mean.shape == (2, 16)
    assert std.shape == (2, 16)
    assert float(std.detach().min()) >= policy.min_std - 1e-6

    chunk = policy.act(obs, text, goal, prev_action, deterministic=True)
    assert chunk.shape == (2, 4, 4)
    assert bool(torch.all(chunk >= -1.0))
    assert bool(torch.all(chunk <= 1.0))


def test_act_policy_nll_is_finite():
    policy = _tiny_act(chunk_size=3)
    obs = torch.randn((2, 25))
    text = torch.zeros((2, 8))
    text[:, 1] = 1.0
    goal = torch.randn((2, 3))
    prev_action = torch.randn((2, 4))
    action = torch.randn((2, 3, 4))

    loss = policy.nll_loss(obs, text, action, goal, prev_action)
    assert torch.isfinite(loss)


def test_act_policy_l1_is_finite():
    policy = _tiny_act(chunk_size=3)
    obs = torch.randn((2, 25))
    text = torch.zeros((2, 8))
    text[:, 1] = 1.0
    goal = torch.randn((2, 3))
    prev_action = torch.randn((2, 4))
    action = torch.randn((2, 3, 4))

    loss = policy.l1_loss(obs, text, action, goal, prev_action)
    assert torch.isfinite(loss)


def test_temporal_ensemble_returns_one_action_per_step():
    policy = _tiny_act(chunk_size=4)
    ensemble = TemporalEnsemblePolicy(policy)
    obs = torch.zeros((1, 25))
    text = torch.zeros((1, 8))
    text[0, 2] = 1.0
    goal = torch.zeros((1, 3))
    prev_action = torch.zeros((1, 4))

    first = ensemble.act(obs, text, goal, prev_action)
    second = ensemble.act(obs, text, goal, prev_action)

    assert first.shape == (1, 1, 4)
    assert second.shape == (1, 1, 4)
    assert len(ensemble._queue) == 2

    ensemble.reset()
    assert len(ensemble._queue) == 0


def test_load_policy_reconstructs_act_checkpoint(tmp_path):
    policy = _tiny_act(chunk_size=3)
    vocab = TextVocabulary(tokens=["a", "b", "c", "d", "e", "f", "g", "h"])
    checkpoint_path = tmp_path / "pick_place_act.pt"
    torch.save(
        {
            "model_state": policy.state_dict(),
            "vocab": vocab.to_dict(),
            "obs_mean": np.zeros(25, dtype=np.float32),
            "obs_std": np.ones(25, dtype=np.float32),
            "config": {
                "model_type": "act",
                "obs_dim": 25,
                "action_dim": 4,
                "text_dim": 16,
                "hidden_dim": 32,
                "min_std": 0.05,
                "chunk_size": 3,
                "goal_dim": 3,
                "prev_action_dim": 4,
                "history_length": 1,
                "d_model": 32,
                "nhead": 4,
                "num_encoder_layers": 1,
                "num_decoder_layers": 1,
                "dim_feedforward": 64,
                "dropout": 0.1,
            },
        },
        checkpoint_path,
    )

    loaded, loaded_vocab, obs_mean, obs_std, _ = load_policy(checkpoint_path)
    assert isinstance(loaded, ACTPolicy)
    assert loaded.chunk_size == 3
    assert loaded_vocab.size == 8
    assert obs_mean.shape == (25,)
    assert obs_std.shape == (25,)


def test_act_policy_accepts_observation_history():
    torch.manual_seed(0)
    policy = ACTPolicy(
        ACTConfig(
            obs_dim=25,
            vocab_size=8,
            action_dim=4,
            text_dim=16,
            chunk_size=4,
            history_length=3,
            d_model=32,
            nhead=4,
            num_encoder_layers=1,
            num_decoder_layers=1,
            dim_feedforward=64,
        )
    )
    obs = torch.randn((2, 3, 25))
    text = torch.zeros((2, 8))
    text[:, 0] = 1.0
    goal = torch.randn((2, 3))
    prev_action = torch.randn((2, 4))

    chunk = policy.act(obs, text, goal, prev_action, deterministic=True)
    assert chunk.shape == (2, 4, 4)


def test_history_wrapper_pads_and_returns_chunk():
    torch.manual_seed(0)
    policy = ACTPolicy(
        ACTConfig(
            obs_dim=25,
            vocab_size=8,
            action_dim=4,
            text_dim=16,
            chunk_size=4,
            history_length=3,
            d_model=32,
            nhead=4,
            num_encoder_layers=1,
            num_decoder_layers=1,
            dim_feedforward=64,
        )
    )
    wrapper = HistoryPolicyWrapper(policy, history_length=3)
    obs = torch.zeros((1, 25))
    text = torch.zeros((1, 8))
    text[0, 1] = 1.0
    goal = torch.zeros((1, 3))
    prev_action = torch.zeros((1, 4))

    chunk = wrapper.act(obs, text, goal, prev_action, deterministic=True)
    assert chunk.shape == (1, 4, 4)
    assert len(wrapper._obs_history) == 1
    wrapper.reset()
    assert len(wrapper._obs_history) == 0
