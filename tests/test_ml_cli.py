from pathlib import Path
import random
import tempfile
import unittest

import torch
from torch import nn

from barricade_game import (
    ACTION_COUNT,
    Action,
    GameState,
    encode_action,
    legal_actions,
)
from ml_cli import (
    QNetwork,
    _save_checkpoint,
    choose_action_with_lookahead,
    load_model,
    rank_actions,
)


class FixedQNetwork(nn.Module):
    def __init__(self, preferred_action: int) -> None:
        super().__init__()
        self.preferred_action = preferred_action

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        scores = torch.zeros(
            (states.shape[0], ACTION_COUNT), dtype=torch.float32, device=states.device
        )
        scores[:, self.preferred_action] = 2.5
        return scores


class ActionRankingTests(unittest.TestCase):
    def test_ranks_only_given_legal_actions_by_q_value(self) -> None:
        state = GameState.initial()
        actions = legal_actions(state)
        preferred = actions[1]
        model = FixedQNetwork(encode_action(preferred, state.current_player))

        ranked = rank_actions(model, state, actions, torch.device("cpu"))

        self.assertEqual(ranked[0], (preferred, 2.5))
        self.assertEqual(len(ranked), len(actions))
        self.assertTrue(all(action in actions for action, _ in ranked))

    def test_default_network_uses_larger_architecture(self) -> None:
        model = QNetwork()

        self.assertEqual(model.stem.out_channels, 64)
        self.assertEqual(len(model.blocks), 5)

    def test_saves_and_loads_checkpoint_architecture(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            model = QNetwork(channels=8, residual_blocks=1)
            _save_checkpoint(model, path, episode=1, seed=3)

            loaded = load_model(path, torch.device("cpu"))

        self.assertEqual(loaded.stem.out_channels, 8)
        self.assertEqual(len(loaded.blocks), 1)

    def test_loads_legacy_48_channel_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pt"
            model = QNetwork(channels=48, residual_blocks=3)
            torch.save(
                {
                    "format_version": 1,
                    "rules": "classic-9x9",
                    "state_dict": model.state_dict(),
                },
                path,
            )

            loaded = load_model(path, torch.device("cpu"))

        self.assertEqual(loaded.stem.out_channels, 48)
        self.assertEqual(len(loaded.blocks), 3)

    def test_lookahead_selects_a_legal_action(self) -> None:
        state = GameState.initial()
        actions = legal_actions(state)
        preferred = actions[1]
        model = FixedQNetwork(encode_action(preferred, state.current_player))

        action, _, ranked, searched = choose_action_with_lookahead(
            model,
            state,
            actions,
            torch.device("cpu"),
            random.Random(3),
            plies=5,
            beam_width=2,
        )

        self.assertIn(action, actions)
        self.assertEqual(len(ranked), len(actions))
        self.assertEqual(len(searched), 2)
        self.assertEqual(max(score for _, score in searched), searched[0][1])
        self.assertTrue(any(candidate == action for candidate, _ in searched))

    def test_lookahead_prefers_path_progress_over_a_neutral_wall(self) -> None:
        state = GameState.initial()
        forward_move = Action("move", 7, 4)
        neutral_wall = Action("wall", 5, 4, "vertical")
        self.assertIn(forward_move, legal_actions(state))
        self.assertIn(neutral_wall, legal_actions(state))
        model = FixedQNetwork(encode_action(neutral_wall, state.current_player))

        action, search_score, _, _ = choose_action_with_lookahead(
            model,
            state,
            [neutral_wall, forward_move],
            torch.device("cpu"),
            random.Random(3),
            plies=1,
            beam_width=2,
        )

        self.assertEqual(action, forward_move)
        self.assertGreater(search_score, 1.0)

    def test_lookahead_does_not_delay_progress_for_a_sideways_q_peak(self) -> None:
        state = GameState.initial()
        forward_move = Action("move", 7, 4)
        sideways_move = Action("move", 8, 5)
        model = FixedQNetwork(encode_action(sideways_move, state.current_player))

        action, _, _, _ = choose_action_with_lookahead(
            model,
            state,
            [sideways_move, forward_move],
            torch.device("cpu"),
            random.Random(3),
            plies=5,
            beam_width=8,
        )

        self.assertEqual(action, forward_move)

    def test_lookahead_takes_an_immediate_win(self) -> None:
        state = GameState(pawns=((1, 4), (8, 8)))
        winning_move = Action("move", 0, 4)
        slower_move = Action("move", 1, 3)
        model = FixedQNetwork(encode_action(slower_move, state.current_player))

        action, score, _, _ = choose_action_with_lookahead(
            model,
            state,
            legal_actions(state),
            torch.device("cpu"),
            random.Random(3),
            plies=5,
            beam_width=8,
        )

        self.assertEqual(action, winning_move)
        self.assertEqual(score, 999)


if __name__ == "__main__":
    unittest.main()
