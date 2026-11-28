import os
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from app import (
    LOGGER,
    _automatic_sign_in,
    _browser_move_turn,
    click_model_move,
    _configure_logging,
    _is_initial_board,
    _load_login_environment,
    _login_credentials,
    _next_move_delay,
    _pause_after_action,
    run,
    _start_browser_game,
    _state_from_snapshot,
    _wait_for_manual_browser_game,
    place_model_wall,
)
from barricade_game import Action, GameState


class BrowserStateParsingTests(unittest.TestCase):
    def test_reads_login_credentials_from_environment(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "BARRICADE_USERNAME": "test-user",
                "BARRICADE_PASSWORD": "test-password",
            },
            clear=True,
        ), patch("builtins.input") as input_prompt, patch(
            "getpass.getpass"
        ) as password_prompt:
            credentials = _login_credentials()

        self.assertEqual(credentials, ("test-user", "test-password"))
        input_prompt.assert_not_called()
        password_prompt.assert_not_called()

    def test_loads_quoted_credentials_from_env_file_without_overriding_environment(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            env_path.write_text(
                'BARRICADE_USERNAME="file-user"\n'
                "BARRICADE_PASSWORD='file-password'\n",
                encoding="utf-8",
            )
            with patch.dict(
                "os.environ", {"BARRICADE_USERNAME": "shell-user"}, clear=True
            ):
                _load_login_environment(env_path)

                self.assertEqual(os.environ["BARRICADE_USERNAME"], "shell-user")
                self.assertEqual(os.environ["BARRICADE_PASSWORD"], "file-password")

    def test_prompts_for_login_credentials_with_hidden_password_input(self) -> None:
        with patch.dict("os.environ", {}, clear=True), patch(
            "builtins.input", return_value="typed-user"
        ) as input_prompt, patch(
            "getpass.getpass", return_value="typed-password"
        ) as password_prompt, patch("app._load_login_environment"):
            credentials = _login_credentials()

        self.assertEqual(credentials, ("typed-user", "typed-password"))
        input_prompt.assert_called_once_with("Barricade username or email: ")
        password_prompt.assert_called_once_with("Barricade password: ")

    def test_automatically_signs_in_with_login_form_selectors(self) -> None:
        username_field = Mock()
        password_field = Mock()
        submit_button = Mock()
        page = Mock()
        page.locator.side_effect = {
            "#login-identifier": username_field,
            "#login-password": password_field,
        }.__getitem__
        page.get_by_role.return_value = submit_button

        with patch("app._login_credentials", return_value=("test-user", "test-password")):
            _automatic_sign_in(page, TimeoutError)

        page.goto.assert_called_once_with(
            "https://barricade.gg/login?source=nav",
            wait_until="domcontentloaded",
        )
        username_field.fill.assert_called_once_with("test-user")
        password_field.fill.assert_called_once_with("test-password")
        page.get_by_role.assert_called_once_with("button", name="Log in", exact=True)
        submit_button.click.assert_called_once_with()
        page.wait_for_function.assert_called_once_with(
            "() => window.location.pathname !== '/login'",
            timeout=30_000,
        )

    def test_move_delay_defaults_to_random_two_to_six_seconds(self) -> None:
        rng = random.Random(42)
        delays = [_next_move_delay(rng, None) for _ in range(25)]

        self.assertTrue(all(2.0 <= delay <= 6.0 for delay in delays))
        self.assertGreater(len(set(delays)), 1)
        self.assertEqual(_next_move_delay(rng, 1.25), 1.25)

    def test_move_pause_is_halved_when_no_walls_remain(self) -> None:
        page = Mock()

        _pause_after_action(page, random.Random(42), 4.0, walls_left=0)

        page.wait_for_timeout.assert_called_once_with(2_000)

    def test_move_pause_is_unchanged_while_walls_remain(self) -> None:
        page = Mock()

        _pause_after_action(page, random.Random(42), 4.0, walls_left=1)

        page.wait_for_timeout.assert_called_once_with(4_000)

    def test_configures_timestamped_log_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log_path = _configure_logging(Path(directory))
            try:
                LOGGER.info("test game diagnostic")
                self.assertEqual(log_path.parent, Path(directory))
                self.assertTrue(log_path.name.startswith("game-"))
                self.assertIn("test game diagnostic", log_path.read_text(encoding="utf-8"))
            finally:
                for handler in LOGGER.handlers[:]:
                    LOGGER.removeHandler(handler)
                    handler.close()

    def test_reads_initial_board_from_browser_snapshot(self) -> None:
        snapshot = {
            "position_step": (115.0, 115.0),
            "pawns": [
                {"id": "1", "transform": "translate(460%, 920%)"},
                {"id": "2", "transform": "translate(460%, 0%)"},
            ],
            "walls": [],
            "wall_counts": [
                {"player": 1, "label": "10/10 barricades"},
                {"player": 0, "label": "10/10 barricades"},
            ],
            "bottom_player": 1,
        }

        state = _state_from_snapshot(snapshot, current_player=None)

        self.assertEqual(state.pawns, ((8, 4), (0, 4)))
        self.assertEqual(state.walls_left, (10, 10))
        self.assertEqual(state.current_player, 1)
        self.assertTrue(_is_initial_board(state))

    def test_detects_winner_from_pawn_at_goal(self) -> None:
        snapshot = {
            "position_step": (115.0, 115.0),
            "pawns": [
                {"id": "1", "transform": "translate(460%, 0%)"},
                {"id": "2", "transform": "translate(460%, 920%)"},
            ],
            "walls": [],
            "wall_counts": [
                {"player": 0, "label": "10/10 barricades"},
                {"player": 1, "label": "10/10 barricades"},
            ],
        }

        state = _state_from_snapshot(snapshot, current_player=0)

        self.assertEqual(state.winner, 0)
        self.assertFalse(_is_initial_board(state))

    def test_local_game_start_navigates_to_requested_url(self) -> None:
        skip_button = Mock()
        skip_button.count.return_value = 0
        page = Mock()
        _start_browser_game(page, "https://barricade.gg/local/test")
        page.goto.assert_called_once_with(
            "https://barricade.gg/local/test", wait_until="domcontentloaded"
        )

    def test_waits_for_manual_computer_game_without_navigating(self) -> None:
        board = Mock()
        board.first.wait_for.return_value = None
        skip_button = Mock()
        skip_button.count.return_value = 0
        page = Mock()
        page.locator.return_value = board
        page.get_by_role.return_value = skip_button
        page.evaluate.side_effect = [None, None, "expert"]

        difficulty = _wait_for_manual_browser_game(page)

        self.assertEqual(difficulty, "expert")
        self.assertEqual(page.evaluate.call_count, 3)
        page.goto.assert_not_called()
        page.add_init_script.assert_called_once()
        board.first.wait_for.assert_called_once_with(
            state="visible", timeout=0
        )
        page.get_by_role.assert_called_once_with(
            "button", name="Skip", exact=True
        )

    def test_continues_when_browser_difficulty_was_not_captured(self) -> None:
        board = Mock()
        board.first.wait_for.return_value = None
        skip_button = Mock()
        skip_button.count.return_value = 0
        page = Mock()
        page.locator.return_value = board
        page.get_by_role.return_value = skip_button
        page.evaluate.side_effect = [None, None, None]

        difficulty = _wait_for_manual_browser_game(page)

        self.assertIsNone(difficulty)

    def test_clicks_matching_browser_move_cell(self) -> None:
        move = Mock()
        move.evaluate.return_value = "10 / 14 / span 1 / span 1"

        accepted = click_model_move([move], Action("move", 4, 6))

        self.assertTrue(accepted)
        move.click.assert_called_once_with()

    def test_discards_move_when_browser_legal_cells_changed(self) -> None:
        move = Mock()
        move.evaluate.return_value = "10 / 16 / span 1 / span 1"

        accepted = click_model_move([move], Action("move", 4, 6))

        self.assertFalse(accepted)
        move.click.assert_not_called()

    def test_identifies_opponent_opening_moves_from_browser_cells(self) -> None:
        opponent_moves = [
            Mock(evaluate=Mock(return_value=area))
            for area in ("2 / 8", "2 / 12", "4 / 10")
        ]
        model_moves = [
            Mock(evaluate=Mock(return_value=area))
            for area in ("16 / 10", "18 / 8", "18 / 12")
        ]

        self.assertEqual(
            _browser_move_turn(opponent_moves, GameState.initial(), 0),
            "opponent",
        )
        self.assertEqual(
            _browser_move_turn(model_moves, GameState.initial(), 0),
            "model",
        )

    def test_resumes_when_browser_resets_to_a_new_game_board(self) -> None:
        initial = GameState.initial()
        active = GameState(pawns=((7, 4), (1, 4)))
        won = GameState(pawns=((0, 4), (1, 4)), winner=0)

        page = Mock()
        page.is_closed.side_effect = [False, False, False, False, True]
        browser = Mock()
        browser.new_page.return_value = page
        playwright = Mock()
        playwright.chromium.launch.return_value = browser
        manager = Mock()
        manager.__enter__ = Mock(return_value=playwright)
        manager.__exit__ = Mock(return_value=None)
        sync_api = types.ModuleType("playwright.sync_api")
        sync_api.TimeoutError = TimeoutError
        sync_api.sync_playwright = Mock(return_value=manager)
        playwright_module = types.ModuleType("playwright")
        playwright_module.sync_api = sync_api

        with patch.dict(
            sys.modules,
            {"playwright": playwright_module, "playwright.sync_api": sync_api},
        ), patch("app._configure_logging"), patch(
            "app._automatic_sign_in"
        ), patch(
            "app._wait_for_manual_browser_game"
        ), patch(
            "app.visible_legal_moves", return_value=[]
        ), patch(
            "app.read_game_state",
            side_effect=[initial, active, won, initial, initial],
        ):
            run("https://barricade.gg/computer", None)

        page.goto.assert_not_called()
        self.assertEqual(page.wait_for_timeout.call_count, 3)
        browser.close.assert_called_once_with()

    def test_reads_wall_positions_and_remaining_counts(self) -> None:
        snapshot = {
            "position_step": (125.0, 125.0),
            "pawns": [
                {"id": "1", "transform": "translate(375%, 875%)"},
                {"id": "2", "transform": "translate(625%, 125%)"},
            ],
            "walls": [
                "slot-horizontal-2-3",
                "slot-vertical-4-1",
            ],
            "wall_counts": [
                {"player": 1, "label": "8/10 barricades"},
                {"player": 0, "label": "9/10 barricades"},
            ],
        }

        state = _state_from_snapshot(snapshot, current_player=1)

        self.assertEqual(state.pawns, ((7, 3), (1, 5)))
        self.assertEqual(state.horizontal_walls, frozenset({(2, 3)}))
        self.assertEqual(state.vertical_walls, frozenset({(4, 1)}))
        self.assertEqual(state.walls_left, (9, 8))
        self.assertEqual(state.current_player, 1)

    def test_selects_wall_orientation_before_clicking_slot(self) -> None:
        events = []
        rack = Mock()
        rack.first = rack
        rack.count.return_value = 1
        rack.is_visible.return_value = True
        source = Mock()
        source.get_attribute.return_value = None
        source.click.side_effect = lambda **kwargs: events.append("select")
        rack.locator.return_value = source

        wall = Mock()
        wall.wait_for.side_effect = lambda **kwargs: events.append("confirm")
        target = Mock()
        target.count.return_value = 1
        target.is_visible.return_value = True
        target.bounding_box.return_value = {"width": 100, "height": 40}
        target.click.side_effect = lambda **kwargs: events.append(
            ("place", kwargs["position"])
        )
        target.locator.return_value = wall

        board = Mock()
        board.locator.return_value = target
        page = Mock()
        page.locator.side_effect = lambda selector: (
            rack if selector == '[data-rack-wall="vertical"]' else board
        )

        place_model_wall(
            page,
            Action(kind="wall", row=5, col=4, orientation="vertical"),
            TimeoutError,
        )

        self.assertEqual(
            events, ["select", ("place", {"x": 50.0, "y": 10.0}), "confirm"]
        )
        target.locator.assert_called_once_with('[data-testid^="wall-bar-"]')

    def test_clicks_slot_when_wall_rack_control_is_not_rendered(self) -> None:
        events = []
        rack = Mock()
        rack.first = rack
        rack.count.return_value = 0

        wall = Mock()
        wall.wait_for.side_effect = lambda **kwargs: events.append("confirm")
        target = Mock()
        target.count.return_value = 1
        target.is_visible.return_value = True
        target.bounding_box.return_value = {"width": 100, "height": 20}
        target.click.side_effect = lambda **kwargs: events.append(
            ("place", kwargs["position"])
        )
        target.locator.return_value = wall

        board = Mock()
        board.locator.return_value = target
        page = Mock()
        page.locator.side_effect = lambda selector: (
            rack if selector == '[data-rack-wall="horizontal"]' else board
        )

        place_model_wall(
            page,
            Action(kind="wall", row=6, col=6, orientation="horizontal"),
            TimeoutError,
        )

        self.assertEqual(
            events, [("place", {"x": 25.0, "y": 10.0}), "confirm"]
        )
        target.locator.assert_called_once_with('[data-testid^="wall-bar-"]')


if __name__ == "__main__":
    unittest.main()
