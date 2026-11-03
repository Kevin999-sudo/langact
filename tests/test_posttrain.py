import numpy as np
import torch

from langact.policies.language_policy import LanguagePolicy
from langact.policies.relation_parser import RelationGoalGrid
from langact.policies.text_encoder import TextVocabulary
from langact.posttrain import rft
from langact.posttrain.dagger import collect_corrections_reactive


def _tiny_policy(vocab_size: int = 8) -> LanguagePolicy:
    torch.manual_seed(0)
    return LanguagePolicy(obs_dim=25, vocab_size=vocab_size, action_dim=4, hidden_dim=16)


def test_act_temperature_scales_exploration() -> None:
    policy = _tiny_policy()
    obs = torch.zeros((1, 25))
    text = torch.zeros((1, 8))
    text[0, 0] = 1.0
    goal = torch.zeros((1, 3))
    prev_action = torch.zeros((1, 4))

    with torch.no_grad():
        mean, std = policy.forward(obs, text, goal, prev_action)
    deterministic = policy.act(obs, text, goal, prev_action, deterministic=True)[0, 0]
    sampled = policy.act(obs, text, goal, prev_action, temperature=0.0)[0, 0]
    assert torch.allclose(deterministic, sampled, atol=1e-6)

    draws = torch.stack(
        [
            policy.act(obs, text, goal, prev_action, temperature=1.0)[0, 0]
            for _ in range(400)
        ]
    )
    empirical = (draws - mean.clamp(-1.0, 1.0)).std(dim=0)
    assert float(empirical.mean()) > 0.5 * float(std.mean())
    assert float(empirical.mean()) < 2.0 * float(std.mean())


def test_rft_seeds_stay_out_of_the_evaluation_range() -> None:
    assert rft.RFT_SEED_BASE > rft.EVAL_SEED_BASE


def test_reactive_dagger_labels_carry_the_real_goal() -> None:
    grid = RelationGoalGrid.build("pick_place")
    instruction = "put the block on the left target"
    vocab = TextVocabulary.build([instruction])
    entries = [
        {
            "seed": 0,
            "relation": "left",
            "instruction": instruction,
            "goal": grid["left"],
        }
    ]
    policy = _tiny_policy(vocab_size=vocab.size)
    obs_mean = np.zeros(25, dtype=np.float32)
    obs_std = np.ones(25, dtype=np.float32)

    observations, actions, texts, goals, prev_actions, stats = collect_corrections_reactive(
        "pick_place",
        entries,
        policy,
        vocab,
        obs_mean,
        obs_std,
        rollouts_per_relation=1,
        max_steps=5,
    )

    assert len(observations) == len(actions) == len(texts) == len(goals) == len(prev_actions)
    assert texts == [instruction] * len(texts)
    assert stats["corrections"] == len(observations)
    np.testing.assert_allclose(goals, np.tile(grid["left"], (len(goals), 1)), rtol=1e-5)
    assert np.all(np.abs(goals) > 1e-3)
    np.testing.assert_array_equal(prev_actions[0], np.zeros(4, dtype=np.float32))
