from dataclasses import asdict
from http.client import HTTPConnection
import json
from random import Random
from struct import unpack_from
import unittest

from carcassonne import Action, Game, PlacedTile, tile_types
from carcassonne.gui import _Session, _server


class GameTests(unittest.TestCase):
    def test_seeded_opening_and_oriented_meeple(self):
        game = Game(seed=5)
        opening = game.state
        self.assertEqual(opening.board, (PlacedTile(0, 0, 3, 0, -1, -1),))
        self.assertEqual((opening.player, opening.tile, opening.remaining), (0, 6, 70))
        self.assertEqual(len(tile_types()), 24)
        self.assertEqual(tile_types()[3].edges, "FRCR")
        next_state = game.step(Action(1, 0, 1, 0))
        self.assertEqual(next_state.board[1], PlacedTile(1, 0, 6, 1, 0, 0))
        self.assertEqual(next_state.meeples, (6, 7))
        self.assertEqual(next_state.player, 1)
        json.dumps(asdict(next_state))
        self.assertEqual(game.reset(), opening)
        self.assertEqual(game.step(Action(1, 0, 1, 0)), next_state)

    def test_reject_invalid_input_without_advancing(self):
        for args in (
            dict(mode="other"),
            dict(players=5),
            dict(seed=2**31),
            dict(seed=None),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Game(**args)
        game = Game()
        before = game.state
        with self.assertRaises(ValueError):
            game.step(Action(0, 0, 0))
        self.assertIs(game.state, before)

    def test_rotated_monastery_accepts_a_monk(self):
        game = Game(seed=427)
        action = Action(-1, 0, 2, 12)
        self.assertIn(action, game.state.actions)
        self.assertEqual(game.step(action).board[0], PlacedTile(-1, 0, 0, 2, 0, 12))

    def test_discard_does_not_skip_a_player(self):
        game = Game(seed=26, players=4)
        for index in (11, 6, 13, 6, 38, 7):
            state = game.step(game.state.actions[index])
        self.assertEqual((len(state.board), state.remaining, state.player), (7, 63, 2))
        self.assertEqual(state.last_position, (-1, -2))
        self.assertEqual(state.discarded, (2,))
        self.assertEqual(game.step(state.actions[0]).discarded, (2,))
        self.assertIsNone(game.reset().last_position)
        self.assertEqual(game.state.discarded, ())

    def test_full_games_both_objectives_and_final_scoring(self):
        competitive = Game(seed=9)
        team = Game(seed=9, mode="collaborative")
        rng = Random(9)
        state = competitive.state
        while not state.done:
            self.assertEqual(state.actions, tuple(sorted(set(state.actions))))
            action = rng.choice(state.actions)
            state = competitive.step(action)
            other = team.step(action)
            self.assertEqual(state.scores, other.scores)
            self.assertEqual(other.utility, (sum(state.scores),) * 2)
            a, b = state.scores
            self.assertEqual(state.utility, (a - b, b - a))
            for i, free in enumerate(state.meeples):
                self.assertEqual(free + sum(t.owner == i for t in state.board), 7)
        self.assertEqual(state.scores, (16, 16))
        self.assertEqual(state.winners, (0, 1))
        self.assertEqual(other.winners, ())
        self.assertEqual(
            (state.player, state.tile, state.remaining, state.actions),
            (None, None, 0, ()),
        )
        with self.assertRaises(RuntimeError):
            competitive.step(action)


class DebuggerTests(unittest.TestCase):
    def test_debugger_serves_one_square_per_tile_type(self):
        with _server(_Session(None, 10, "competitive"), 0) as server:
            client = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
            self.addCleanup(client.close)
            client.request("GET", "/tiles.png")
            server.handle_request()
            response = client.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers["Content-Type"], "image/png")
            png = response.read()
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        width, height = unpack_from(">II", png, 16)  # PNG IHDR
        side = width // 6
        self.assertEqual(width % 6, 0)
        self.assertEqual(width * height, len(tile_types()) * side**2)

    def test_step_from_local_gui_returns_json_and_rejects_other_origins(self):
        for host, status in (
            ("localhost", 200),
            ("127.0.0.1", 200),
            ("other.test", 403),
        ):
            with (
                self.subTest(host=host),
                _server(_Session(None, 2084, "competitive"), 0) as server,
            ):
                port = server.server_port
                client = HTTPConnection("127.0.0.1", port, timeout=3)
                self.addCleanup(client.close)
                headers = {
                    "Host": f"{host}:{port}",
                    "Origin": f"http://{host}:{port}",
                    "Content-Type": "application/json",
                }
                client.request("POST", "/step", '{"index":25,"version":0}', headers)
                server.handle_request()
                response = client.getresponse()
                self.assertEqual(response.status, status)
                self.assertEqual(
                    response.headers.get_content_type(), "application/json"
                )
                body = json.load(response)
                if status == 200:
                    self.assertEqual(len(body["board"]), 2)
                else:
                    self.assertIn("error", body)

    def test_rewind_restores_draw_and_prediction_without_rerunning_policy(self):
        calls = []

        def policy(state):
            calls.append(state)
            return state.actions[-1]

        session = _Session(policy, 2084, "competitive")
        session.update("/step", {"index": 0, "version": 0})
        before = session.game.state
        session.update("/step", {"index": 1, "version": 1})
        after = session.game.state
        session.update("/undo", {"version": 2})
        self.assertEqual(session.game.state, before)
        self.assertEqual(session.pick, len(before.actions) - 1)
        self.assertEqual(len(calls), 3)
        session.update("/step", {"index": 1, "version": 3})
        self.assertEqual(session.game.state, after)

    def test_illegal_policy_moves_are_previewed_but_never_played(self):
        for move in (Action(0, 0, 0), Action(5, 3, 0), Action(0, -1, 0)):
            with self.subTest(move=move):
                session = _Session(lambda _: move, 2084, "competitive")
                original = session.game.state
                snapshot = session.snapshot()
                self.assertEqual(snapshot["proposal"], asdict(move))
                self.assertIsNone(snapshot["pick"])
                self.assertIsNone(snapshot["error"])
                with self.assertRaises(ValueError):
                    session.update("/step", {"index": -1, "version": 0})
                self.assertIs(session.game.state, original)
                session.update("/step", {"index": 0, "version": 0})
                session.update("/undo", {"version": 1})
                self.assertEqual(session.game.state, original)
                self.assertEqual(session.proposal, move)

    def test_malformed_policy_output_still_reports_an_error(self):
        session = _Session(lambda _: None, 0, "competitive")
        self.assertIsNone(session.proposal)
        self.assertIn("Action", session.error)
