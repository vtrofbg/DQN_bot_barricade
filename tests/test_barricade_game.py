import unittest
import random

from barricade_game import (
    Action,
    GameState,
    apply_action,
    decode_action,
    encode_action,
    encode_state,
    legal_actions,
    legal_moves,
    shortest_distance,
)


class BarricadeRulesTests(unittest.TestCase):
    def test_initial_position_has_three_moves_and_legal_walls(self) -> None:
        state = GameState.initial()
        actions = legal_actions(state)
        self.assertEqual(len(legal_moves(state)), 3)
        self.assertEqual(len(actions), 131)

    def test_turn_alternates_after_either_action(self) -> None:
        state = GameState.initial()
        moved = apply_action(state, Action("move", 7, 4))
        self.assertEqual(moved.current_player, 1)

        wall_action = next(action for action in legal_actions(moved) if action.kind == "wall")
        walled = apply_action(moved, wall_action)
        self.assertEqual(walled.current_player, 0)
        self.assertEqual(walled.walls_left, (10, 9))

    def test_jump_and_diagonal_jump_rules(self) -> None:
        adjacent = GameState(pawns=((4, 4), (3, 4)))
        adjacent_moves = {(move.row, move.col) for move in legal_moves(adjacent)}
        self.assertIn((2, 4), adjacent_moves)
        self.assertNotIn((3, 3), adjacent_moves)

        blocked_behind = GameState(
            pawns=((4, 4), (3, 4)),
            horizontal_walls=frozenset({(2, 4)}),
        )
        blocked_moves = {(move.row, move.col) for move in legal_moves(blocked_behind)}
        self.assertIn((3, 3), blocked_moves)
        self.assertIn((3, 5), blocked_moves)
        self.assertNotIn((2, 4), blocked_moves)

    def test_wall_blocks_crossing_and_preserves_a_route(self) -> None:
        state = GameState.initial()
        wall = Action("wall", 7, 3, "horizontal")
        walled = apply_action(state, wall)
        self.assertTrue(shortest_distance(walled, 0) > 8)
        self.assertNotIn((7, 4), {(move.row, move.col) for move in legal_moves(walled, 0)})

    def test_barricades_only_cross_in_the_allowed_gap(self) -> None:
        short_wall = GameState(vertical_walls=frozenset({(3, 3)}))
        short_crossing = Action("wall", 3, 3, "horizontal")
        self.assertNotIn(short_crossing, legal_actions(short_wall))

        joined_walls = GameState(vertical_walls=frozenset({(2, 3), (4, 3)}))
        gap_crossing = Action("wall", 3, 3, "horizontal")
        self.assertIn(gap_crossing, legal_actions(joined_walls))

    def test_action_encoding_round_trips_in_both_perspectives(self) -> None:
        actions = (
            Action("move", 7, 4),
            Action("wall", 2, 5, "horizontal"),
            Action("wall", 6, 1, "vertical"),
        )
        for player in (0, 1):
            for action in actions:
                self.assertEqual(decode_action(encode_action(action, player), player), action)

    def test_state_encoding_uses_current_player_perspective(self) -> None:
        state = GameState.initial()
        encoded = encode_state(state)
        plane_size = 9 * 9
        self.assertEqual(len(encoded), 8 * plane_size)
        self.assertEqual(encoded[8 * 9 + 4], 255)
        self.assertEqual(encoded[plane_size + 4], 255)
        self.assertEqual(encoded[6 * plane_size], 255)
        self.assertEqual(encoded[7 * plane_size + 8 * 9], 255)

        switched = apply_action(state, Action("move", 7, 4))
        switched_encoding = encode_state(switched)
        self.assertEqual(switched_encoding[8 * 9 + 4], 255)
        self.assertEqual(switched_encoding[plane_size + 1 * 9 + 4], 255)

    def test_random_legal_sequence_keeps_both_paths_open(self) -> None:
        rng = random.Random(12)
        state = GameState.initial()
        for _ in range(40):
            actions = legal_actions(state)
            self.assertTrue(actions)
            state = apply_action(state, rng.choice(actions), validate=False)
            self.assertLess(shortest_distance(state, 0), 81)
            self.assertLess(shortest_distance(state, 1), 81)
            if state.winner is not None:
                break


if __name__ == "__main__":
    unittest.main()
