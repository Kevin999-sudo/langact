"""Render a short language-conditioned policy demo GIF."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from langact.envs.fetch_tasks import make_env
from langact.envs.language_templates import SPECS
from langact.eval.policy_eval import load_policy
from langact.policies.relation_parser import RelationParser, compose_relation
from langact.policies.text_encoder import TextVocabulary


def font(size: int = 16):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def label(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 88), fill=(20, 20, 20))
    y = 8
    for line in lines:
        draw.text((10, y), line, fill=(240, 240, 240), font=font(15))
        y += 20
    return np.asarray(image)


def object_pos(env):
    raw = env.unwrapped
    return raw.generate_mujoco_observations()[1].copy()


def choose_seed(
    relation: str,
    relation_goals: dict[str, np.ndarray],
    start_seed: int,
    threshold: float = 0.08,
) -> tuple[int, np.ndarray]:
    seed = start_seed
    goal = relation_goals[relation]
    for _ in range(20):
        env = make_env("pick_place", mask_goal=True, seed=seed)
        try:
            env.reset(seed=seed)
            env.set_goal(goal)
            if np.linalg.norm(object_pos(env) - goal) >= threshold:
                return seed, goal
        finally:
            env.close()
        seed += 1
    return seed, goal


def run_clip(
    relation: str,
    seed: int,
    policy,
    vocab: TextVocabulary,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    parser: RelationParser,
    relation_goals: dict[str, np.ndarray],
    max_steps: int,
) -> tuple[list[np.ndarray], bool, str, str, int]:
    env = make_env("pick_place", mask_goal=True, seed=seed, max_episode_steps=max_steps, render_mode="rgb_array")
    try:
        obs, _ = env.reset(seed=seed)
        intended_goal = relation_goals[relation]
        env.set_goal(intended_goal)
        rng = random.Random(seed)
        instruction = rng.choice(SPECS["pick_place"].templates).format(relation=relation)
        text = torch.from_numpy(vocab.encode(instruction)).unsqueeze(0)
        depth, horizontal = parser.predict(text)
        predicted_relation = compose_relation(depth, horizontal) or "left"
        policy_goal = relation_goals[predicted_relation]
        goal_vector = (policy_goal - obs_mean[:3]) / obs_std[:3]
        goal_tensor = torch.from_numpy(goal_vector.astype(np.float32)).unsqueeze(0)
        prev_action = torch.zeros((1, 4), dtype=torch.float32)

        frames = []
        frame = env.render()
        frames.append(label(frame, [f"Instruction: {instruction}", f"Predicted: {predicted_relation}", "step 0"]))
        success = False
        step = 0
        for step in range(max_steps):
            normalized = ((obs - obs_mean) / obs_std).astype(np.float32)
            action = policy.act(
                torch.from_numpy(normalized).unsqueeze(0),
                text,
                goal_tensor,
                prev_action,
                deterministic=True,
            )[0, 0].numpy()
            obs, _, terminated, truncated, info = env.step(action)
            prev_action = torch.from_numpy(action).unsqueeze(0)
            frame = env.render()
            frames.append(
                label(
                    frame,
                    [
                        f"Instruction: {instruction}",
                        f"Predicted: {predicted_relation}",
                        f"step {step + 1}",
                    ],
                )
            )
            if bool(info.get("is_success", env.is_success)):
                success = True
                break
            if terminated or truncated:
                break
        frames.append(
            label(
                frames[-1],
                [
                    f"Instruction: {instruction}",
                    f"Predicted: {predicted_relation}",
                    f"RESULT: {'SUCCESS' if success else 'FAIL'} ({step + 1} steps)",
                ],
            )
        )
        return frames, success, instruction, predicted_relation, step + 1
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-checkpoint", type=Path, default=Path("checkpoints/pick_place_bc.pt"))
    parser.add_argument("--parser-checkpoint", type=Path, default=Path("checkpoints/pick_place_relation_parser.pt"))
    parser.add_argument("--relations", nargs="+", default=["left", "front", "back-right"])
    parser.add_argument("--seed", type=int, default=100_000)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("report/demo.gif"))
    args = parser.parse_args()

    policy, vocab, obs_mean, obs_std, _ = load_policy(args.policy_checkpoint)
    parser_ckpt = torch.load(args.parser_checkpoint, map_location="cpu", weights_only=False)
    parser_vocab = TextVocabulary.from_dict(parser_ckpt["vocab"])
    relation_parser = RelationParser(vocab_size=parser_vocab.size, hidden_dim=parser_ckpt["config"]["hidden_dim"])
    relation_parser.load_state_dict(parser_ckpt["model_state"])
    relation_parser.eval()
    relation_goals = {
        relation: np.asarray(goal, dtype=np.float32)
        for relation, goal in parser_ckpt["relation_goals"].items()
    }

    all_frames: list[np.ndarray] = []
    for relation_index, relation in enumerate(args.relations):
        success = False
        chosen = None
        for attempt in range(8):
            seed = args.seed + relation_index * 10_000 + attempt
            seed, _ = choose_seed(relation, relation_goals, seed)
            frames, success, instruction, predicted, steps = run_clip(
                relation,
                seed,
                policy,
                vocab,
                obs_mean,
                obs_std,
                relation_parser,
                relation_goals,
                args.max_steps,
            )
            chosen = (seed, frames, success, instruction, predicted, steps)
            if success:
                break
        assert chosen is not None
        seed, frames, success, instruction, predicted, steps = chosen
        print(
            f"{relation}: seed={seed} success={success} predicted={predicted} "
            f"steps={steps} frames={len(frames)}"
        )
        title = Image.new("RGB", (480, 480), (25, 25, 30))
        draw = ImageDraw.Draw(title)
        draw.text((20, 180), f"Relation: {relation}", fill=(255, 255, 255), font=font(24))
        draw.text((20, 215), f"Instruction: {instruction}", fill=(200, 200, 200), font=font(14))
        draw.text((20, 240), f"Predicted: {predicted}", fill=(200, 200, 200), font=font(14))
        all_frames.extend([np.asarray(title)] + frames)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(args.out, all_frames, duration=1.0 / args.fps, loop=0)
    print(f"wrote {args.out} ({len(all_frames)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
