"""The NiceGUI page, driven in-process by NiceGUI's simulated user (no browser).

These tests build the real page with a small, fast experiment and check that the
controls drive the real simulator and agent.
"""

from __future__ import annotations

import asyncio

import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from rl_traffic_lab.config import ExperimentConfig
from rl_traffic_lab.game import GameResult
from rl_traffic_lab.ui import app as app_module
from rl_traffic_lab.ui.lab_panel import BASIC, PRESETS
from rl_traffic_lab.ui.session import LabSession
from rl_traffic_lab.ui.settings import Settings
from rl_traffic_lab.ui.theme import LIGHT, SERIES
from rl_traffic_lab.ui.tour import STEPS

pytestmark = pytest.mark.ui


@pytest.fixture
def small_cfg() -> ExperimentConfig:
    return ExperimentConfig().with_updates(
        sim={"episode_duration": 120},
        train={
            "num_episodes": 4,
            "eval_every": 2,
            "eval_episodes_during_training": 1,
            "eval_episodes": 2,
        },
    )


@pytest.fixture
def sessions(monkeypatch, tmp_path, small_cfg) -> list[LabSession]:
    """Make the page build its LabSession on a temp folder with a thread backend."""
    created: list[LabSession] = []

    def factory() -> LabSession:
        s = LabSession(small_cfg, root=tmp_path, job_backend="thread")
        created.append(s)
        return s

    monkeypatch.setattr(app_module, "LabSession", factory)
    return created


async def test_page_renders_all_tabs(sessions):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        await user.should_see("RL Traffic Lab")
        for tab in (
            "Live Lab",
            "Side by side",
            "Tournament",
            "You vs. agent",
            "Training",
            "Policy & decisions",
            "Experiment Lab",
            "Compare runs",
        ):
            await user.should_see(tab)
        await user.should_see("waiting for first decision")
    assert len(sessions) == 1


async def test_decision_button_runs_one_real_q_learning_decision(sessions):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        session = sessions[0]
        assert session.live.time == 0
        user.find(kind=ui.button, content="Decision").click()
        await asyncio.sleep(0.05)
        # A full decision interval was simulated and learnt from.
        assert len(session.decisions) == 1
        assert session.live.time >= session.config.sim.decision_interval
        assert session.agent.updates == 1
        await user.should_not_see("waiting for first decision")


async def test_fast_training_runs_to_completion(sessions):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        session = sessions[0]
        user.find(kind=ui.button, content="Start training").click()
        for _ in range(200):
            await asyncio.sleep(0.05)
            session.poll_training()
            if session.job is not None and session.job.finished:
                break
        session.poll_training()
        assert session.agent.episodes_trained == session.config.train.num_episodes
        assert len(session.history) == session.config.train.num_episodes


@pytest.fixture
def contexts(monkeypatch, sessions) -> list[app_module.PageContext]:
    created: list[app_module.PageContext] = []

    class Recorded(app_module.PageContext):
        def __init__(self, session) -> None:
            super().__init__(session)
            created.append(self)

    monkeypatch.setattr(app_module, "PageContext", Recorded)
    return created


async def test_choosing_a_policy_slice_stops_following_the_live_state(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        policy = contexts[0].policy
        assert policy.follow
        policy.slice.phase_toggle.set_value(1)  # the live state is NS green
        policy.refresh(force=True)
        assert policy.slice.phase == 1 and policy.slice.phase_toggle.value == 1
        assert not policy.follow and not policy.follow_switch.value
        policy.follow_switch.set_value(True)
        assert policy.slice.phase == 0 and policy.slice.phase_toggle.value == 0 and policy.follow


async def test_policy_view_adapts_to_an_agent_with_other_bins(contexts, small_cfg):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        ctx.policy.selected = (5, 5)
        ctx.policy.slice.age_toggle.set_value(2)
        cfg = small_cfg.with_updates(agent={"queue_bins": (0, 1, 4), "green_age_bins": (0, 10)})
        ctx.session.apply_config(cfg)
        ctx.on_config_applied()
        assert ctx.policy.selected is None
        assert list(ctx.policy.slice.age_toggle.options) == [0, 1]
        assert ctx.policy.slice.age_bin == 0


async def test_cleared_field_is_reported_not_ignored(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        lab = contexts[0].lab
        lab.inputs[("agent", "learning_rate")].set_value(None)
        assert lab.pending.text == (
            "Invalid: Learning rate α: enter a value. "
            'Switch on "Show advanced settings" to correct it.'
        )
        assert not lab.apply_btn.enabled
        lab.revert()
        assert "No pending changes" in lab.pending.text


async def test_loading_a_run_shows_greedy_mode(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        while ctx.session.live.tick() is not None:
            pass
        path = ctx.session.save("demo")
        ctx.compare.refresh_runs()
        ctx.compare.table.selected = [{"run": path.name}]
        with ctx.compare.table:
            ctx.compare.load_into_session()
        assert ctx.session.live.mode.value == ctx.live.mode_select.value == "greedy"
        assert ctx.session.agent.episodes_trained == 1


async def test_view_can_show_what_the_controller_sees(contexts, small_cfg):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        live = ctx.live

        def sight() -> str:
            return live.view._props["sight"]

        assert sight() == "everything"
        user.find(kind=ui.switch, content="Show what the controller sees").click()
        assert sight() == "halted"
        for mode, expected in (
            ("pressure", "all_cars"),
            ("webster", "nothing"),
            ("queue", "halted"),
        ):
            live.mode_select.set_value(mode)
            assert sight() == expected
        live.mode_select.set_value("greedy")
        ctx.session.apply_config(small_cfg.with_updates(agent={"sees": "all_cars"}))
        ctx.on_config_applied()
        assert sight() == "all_cars"
        assert live.queues_label.text.startswith("Cars seen")
        assert ctx.policy.chart.options["xAxis"]["name"] == "East–West cars seen"


async def test_presets_for_the_agents_sight(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        ctx.lab.preset.set_value("Agent sees all cars + shrinking α (strongest agent)")
        with ctx.lab.table:
            ctx.lab.apply()
        agent = ctx.session.agent
        assert agent.sees == "all_cars" and agent.learning_rate(0, 0) == 0.5
        assert "sees all cars" in ctx.header_info.text
        # The name field shows the preset's name, the same one that is used for saving.
        assert ctx.lab.name.value == ctx.session.config.name == "agent-sees-all-cars-shrinking"
        ctx.lab.preset.set_value("Slow learning (α = 0.03)")
        assert ctx.lab.name.value == "slow-learning"
        ctx.lab.revert()
        assert ctx.lab.name.value == "agent-sees-all-cars-shrinking"


async def test_side_by_side_plays_both_and_never_trains(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        duel, session = ctx.duel, ctx.session
        assert "not been trained yet" in duel.hint.text
        user.find("Side by side").click()
        duel.toggle_play()
        for _ in range(5):
            duel.on_timer()
        assert duel.pair.time > 0
        assert duel.kpis[0]["mean"].text.endswith(" s")
        duel.finish()
        assert duel.pair.done and not duel.playing
        assert "finished" in duel.episode_label.text
        assert len(duel.c_waited.options["series"]) == 2
        assert session.agent.updates == 0 and session.agent.episodes_trained == 0


async def test_side_by_side_follows_the_sessions_agent(contexts, small_cfg):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        duel, session = ctx.duel, ctx.session

        def train_one_episode() -> None:
            while session.live.tick() is not None:
                pass

        train_one_episode()
        duel.sync()  # not started yet: take the newest agent
        assert duel.contenders[1].episodes == 1 and duel.hint.text == ""
        duel.pair.tick()
        session.live.reset_episode()
        train_one_episode()
        duel.sync()  # running: keep the agent it started with, but say so
        assert duel.contenders[1].episodes == 1 and "has 2 now" in duel.hint.text
        duel.restart()
        assert duel.contenders[1].episodes == 2
        duel.pair.tick()
        session.apply_config(small_cfg.with_updates(traffic={"scenario": "uneven"}))
        ctx.on_config_applied()  # another experiment: start over
        assert duel.pair.time == 0 and duel.contenders[1].episodes == 0


async def test_side_by_side_choices(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        duel = ctx.duel
        path = ctx.session.save("demo")
        ctx.compare.refresh_runs()  # also lists runs saved before any training
        assert [r["run"] for r in ctx.compare.table.rows] == [path.name]
        duel.on_show()  # a run saved meanwhile can be chosen
        duel.selects[0].set_value(f"run:{path.name}")
        duel.selects[1].set_value("rule:Max-pressure")
        assert [c.label for c in duel.contenders] == [path.name, "Max-pressure"]
        user.find(kind=ui.switch, content="Show what each controller sees").click()
        assert [v._props["sight"] for v in duel.views] == ["halted", "all_cars"]
        first = duel.pair.sides[0].env.sim.arrivals
        duel.next_traffic()
        assert duel.pair.traffic == 1
        assert (duel.pair.sides[0].env.sim.arrivals != first).any()
        for f in path.iterdir():
            f.unlink()
        with duel.hint:
            duel.restart()  # the run is gone: fall back instead of breaking the page
        assert duel.selects[0].value == "untrained"


async def test_switching_to_the_left_turn_junction(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        assert not ctx.policy.slice.other_toggles
        ctx.lab.inputs[("sim", "junction")].set_value("left_turns")
        assert ctx.lab.apply_btn.enabled
        with ctx.lab.pending:
            ctx.lab.apply()

        live, policy = ctx.session.live, ctx.policy
        assert ctx.session.agent.encoder.n_states == 1944
        names = [lane["name"] for lane in ctx.live.view._props["geometry"]["lanes"]]
        assert names == ["N", "N left", "S", "S left", "E", "W"]
        assert list(policy.slice.phase_toggle.options.values())[1] == "NS left green"
        for _ in range(100):
            live.tick()
            ctx.live.refresh_side()
            policy.refresh(force=True)
            assert policy.slice.phase == live.observation.phase  # the map follows the live state
        assert "N left" in ctx.live.queues.content

        (left_turn,) = policy.slice.other_toggles
        left_turn.set_value(2)
        assert policy.slice.others == (2,) and not policy.follow
        policy._on_click(type("Click", (), {"data": {"value": [1, 3, 0]}}))
        assert policy.inspect_title.text.startswith(
            "NS queue 6–9 · NS left queue 3–5 · EW queue 1–2"
        )

        ctx.lab.inputs[("sim", "junction")].set_value("crossroads")
        with ctx.lab.pending:
            ctx.lab.apply()
        assert policy.slice.others == () and not policy.slice.other_toggles


async def test_switching_to_two_linked_junctions(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        panel, live = ctx.live, ctx.session.live
        assert not panel.site_toggle.visible and "green_wave" not in panel.mode_select.options

        ctx.lab.inputs[("sim", "junction")].set_value("linked_crossroads")
        with ctx.lab.pending:
            ctx.lab.apply()
        assert panel.view._props["geometry"]["sites"] == ["West", "East"]
        assert panel.site_toggle.visible
        assert panel.site_toggle.options == {0: "West light", 1: "East light"}
        panel.step_decision()
        assert "West light" in live.current_decision.episode_label
        panel.site_toggle.set_value(1)
        assert live.site == 1
        assert live.current_decision.state_label in panel.state_label.text
        assert panel.kpi_second.text.endswith(" s")

        panel.mode_select.set_value("green_wave")
        panel.finish_episode()
        assert live.episode_done and live.env.episode_metrics().throughput > 0

        with ctx.duel.hint:
            ctx.duel.on_show()  # what opening the tab does
            ctx.duel.selects[0].set_value("rule:Green wave")
            ctx.duel.finish()
        assert ctx.duel.pair.done and "did better" in ctx.duel.verdict.text

        # Back to one junction: the second light and its controller are gone.
        ctx.lab.inputs[("sim", "junction")].set_value("crossroads")
        with ctx.lab.pending:
            ctx.lab.apply()
        assert not panel.site_toggle.visible and live.site == 0
        assert panel.mode_select.value == "webster"
        assert "green_wave" not in panel.mode_select.options
        assert ctx.duel.keys == ["untrained", "agent"]  # no green wave with a single light
        assert ctx.duel.selects[0].value == "untrained"


async def test_learning_replay_steps_through_real_stages(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        replay, session = ctx.replay, ctx.session
        assert "Not trained yet" in replay.story.text and not replay.learn_btn.enabled
        for _ in range(4):
            while session.live.tick() is not None:
                pass
            session.live.reset_episode()
        user.find("Learning replay").click()
        await asyncio.sleep(0.05)
        assert replay.stage.episode == 4  # it follows the newest stage
        assert replay.stage_label.text == "After 4 of 4 training episodes"
        trained = session.agent.q.copy()

        replay.toggle_learning()
        assert replay.index == 0 and replay.learning
        shown = [replay.stage.episode]
        for _ in range(40):
            replay.on_timer()
            if replay.stage.episode != shown[-1]:
                shown.append(replay.stage.episode)
                assert (replay.agent.q == replay.stage.q).all()
                assert replay.side.env.time == replay.time == 60  # always the same second
        assert shown == [0, 1, 2, 3, 4] and not replay.learning

        replay.stage_slider.set_value(1)
        replay.on_timer()
        assert replay.stage.episode == 1 and "Since episode 0" in replay.story.text
        replay.time_slider.set_value(20)
        replay.on_timer()
        assert replay.side.env.time == 20
        replay.toggle_driving()
        for _ in range(500):
            replay.on_timer()
        assert replay.time == 120 and not replay.driving
        assert replay.side.env.episode_metrics().throughput > 0
        replay.toggle_driving()  # at the end: start the same cars again
        assert replay.time == 0 and replay.driving
        assert (session.agent.q == trained).all()  # replaying teaches nothing


async def test_learning_replay_follows_a_new_experiment(contexts, small_cfg):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        replay = ctx.replay
        while ctx.session.live.tick() is not None:
            pass
        ctx.refresh_all()
        assert replay.stage.episode == 1
        replay.step(-1)
        ctx.session.live.reset_episode()
        while ctx.session.live.tick() is not None:
            pass
        ctx.refresh_all()
        assert replay.stage.episode == 0 and len(replay.stages) == 3  # an older stage stays

        ctx.session.apply_config(
            small_cfg.with_updates(
                sim={"junction": "left_turns", "episode_duration": 90},
            )
        )
        ctx.on_config_applied()
        replay.on_show()
        assert len(replay.stages) == 1 and replay.time == 45
        (left_turn,) = replay.slice.other_toggles
        left_turn.set_value(1)
        assert replay.slice.others == (1,)

        ctx.session.apply_config(small_cfg.with_updates(sim={"junction": "linked_crossroads"}))
        ctx.on_config_applied()
        replay.on_show()
        assert replay.view._props["geometry"]["sites"] == ["West", "East"]


async def test_linked_preset_has_a_maximum_green(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        ctx.lab.preset.set_value("Two linked crossroads + strongest agent, maximum green 45 s")
        with ctx.lab.pending:
            ctx.lab.apply()
        assert ctx.session.config.sim.max_green == 45
        assert ctx.session.config.name == "two-linked-crossroads-strongest-agent"


async def test_tournament_race_never_trains(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        cup, session = ctx.tournament, ctx.session
        assert cup.keys[:2] == ["untrained", "agent"] and len(cup.keys) == 6
        user.find("Tournament").click()
        cup.toggle_play()
        for _ in range(5):
            cup.on_timer()
        assert cup.race.time == 4 and cup.playing  # 0.5 s at 8 times the speed
        cup.finish()
        assert cup.race.done and not cup.playing
        assert "finished" in cup.race_label.text and "this race" in cup.verdict.text
        waited = [side.waited[-1] for side in cup.race.sides]
        winner = waited.index(min(waited))
        assert cup.places[winner].text == "1" and cup.badges[winner].text == "1st"
        assert cup.labels[winner] in cup.verdict.text
        assert len(cup.c_race.options["series"]) == len(cup.views) == 6
        assert session.agent.updates == 0 and session.agent.episodes_trained == 0


async def test_tournament_championship(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        panel, session = ctx.tournament, ctx.session
        user.find("Tournament").click()
        assert not panel.cup_results.visible
        panel.rounds.set_value(3)
        with panel.hint:
            await panel.toggle_championship()
        assert panel.cup.done and not panel.cup_running
        assert panel.cup_label.text == "3 of 3 rounds"
        waits = [float(row["wait"].split()[0]) for row in panel.table.rows]
        assert len(waits) == 6 and waits == sorted(waits)
        assert panel.table.rows[0]["name"] in panel.cup_verdict.text
        # The same numbers as the evaluation in the Experiment Lab.
        rows = [r for r in session.run_comparison(3) if r["controller"] == "Max-pressure"]
        (shown,) = (row for row in panel.table.rows if row["name"] == "Max-pressure")
        average = sum(r["mean_wait"] for r in rows) / 3
        assert shown["wait"].startswith(f"{average:.1f} ±")

        while session.live.tick() is not None:
            pass
        panel.sync()
        assert "has 1 now" in panel.cup_hint.text  # still shown, but marked as out of date

        with panel.hint:
            panel.select.set_value(["agent", "rule:Max-pressure"])
        assert panel.cup is None and not panel.cup_results.visible


async def test_stopping_a_championship_keeps_the_rounds_played(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        panel = contexts[0].tournament
        user.find("Tournament").click()
        panel.rounds.set_value(100)
        with panel.hint:
            running = asyncio.create_task(panel.run_championship())
            while not (panel.cup and panel.cup.played):
                await asyncio.sleep(0.01)
            assert panel.cup_btn.text == "Stop"
            await panel.toggle_championship()
            await running
        assert 0 < panel.cup.played < 100 and "stopped" in panel.cup_label.text
        assert panel.table.rows and panel.cup_btn.text == "Run championship"


async def test_tournament_field(contexts, small_cfg):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        panel = ctx.tournament
        path = ctx.session.save("demo")
        run = f"run:{path.name}"
        user.find("Tournament").click()
        await asyncio.sleep(0.05)
        colors = dict(panel.colors)
        with panel.hint:
            panel.select.set_value(["agent"])  # nobody to race against
            assert len(panel.keys) == 6 and panel.select.value == panel.keys
            panel.select.set_value(["agent", "rule:Max-pressure", run])
            assert panel.labels[-1] == path.name[16:]  # without the timestamp
            assert {k: panel.colors[k] for k in panel.keys[:2]} == {
                k: colors[k] for k in panel.keys[:2]
            }
            panel.finish()

            # The run belongs to another junction now, so it is left out.
            ctx.session.apply_config(small_cfg.with_updates(sim={"junction": "linked_crossroads"}))
            ctx.on_config_applied()
            assert panel.keys == panel.select.value == ["agent", "rule:Max-pressure"]
            assert panel.race.time == 0
            assert panel.views[0]._props["geometry"]["sites"] == ["West", "East"]
            panel.select.set_value(["agent", "rule:Green wave"])
            ctx.session.apply_config(small_cfg)  # no green wave with a single light
            ctx.on_config_applied()
        assert len(panel.keys) == 2 and "rule:Green wave" not in panel.keys
        panel.finish()
        assert panel.race.done


async def test_the_default_field_follows_the_junction(contexts, small_cfg):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        ctx.session.apply_config(small_cfg.with_updates(sim={"junction": "linked_crossroads"}))
        ctx.on_config_applied()
        assert ctx.tournament.keys[-1] == "rule:Green wave" and len(ctx.tournament.keys) == 7


async def test_playing_against_the_agent(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        panel, session = ctx.game, ctx.session
        user.find("You vs. agent").click()
        await asyncio.sleep(0.05)
        assert "not been trained yet" in panel.hint.text and panel.score.text == "–"
        panel.on_key("Space")
        assert not panel.game.player.requested  # keys do nothing before the start
        with panel.hint:
            panel.toggle_play()
        assert panel.controls._props["data-game-keys"] == "Space"
        for _ in range(3):
            panel.on_timer()
        assert panel.game.time == 1
        panel.on_key("ArrowLeft")  # only for linked junctions
        panel.on_key("Space")
        assert panel.game.player.requested == {0}
        assert panel.buttons[0].text == "Switching in 4 s [Space]"
        while panel.game.time < 7:
            panel.on_timer()
        assert panel.game.you.env.sim.signal.switches == 1
        assert panel.buttons[0].text == "Light is changing [Space]"

        panel.toggle_play()  # pause: no time to think in peace
        assert "data-game-keys" not in panel.controls._props and panel.play_btn.text == "Continue"
        panel.press(0)
        assert not panel.game.player.requested
        with panel.hint:
            panel.toggle_play()
        user.find("Live Lab").click()
        await asyncio.sleep(0.05)
        assert not panel.playing  # leaving the tab pauses the game
        with panel.hint:
            panel.toggle_play()
        while panel.playing:
            panel.on_timer()
        assert panel.game.done and panel.score.text == str(panel.game.score)
        (result,) = session.games
        assert result.score == panel.game.score and result.length == 120
        (row,) = panel.table.rows
        assert row["opponent"] == "Your agent (0 episodes)" and row["cars"] == "#1"
        assert session.agent.updates == 0 and session.agent.episodes_trained == 0

        panel.next_traffic()
        assert panel.game.traffic == 1 and panel.game.time == 0 and len(session.games) == 1


async def test_the_opponent_can_be_chosen_and_hidden(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        panel = ctx.game
        user.find("You vs. agent").click()
        await asyncio.sleep(0.05)
        panel.select.set_value("rule:Max-pressure")
        panel._on_hide(type("E", (), {"value": True}))
        with panel.hint:
            panel.toggle_play()
        for _ in range(100):
            panel.on_timer()
        assert not panel.areas[1].visible and panel.cover.visible and panel.score.text == "–"
        assert "Max-pressure" not in panel.verdict.text
        assert len(panel.chart.options["series"]) == 1
        while panel.playing:
            panel.on_timer()
        assert panel.areas[1].visible and len(panel.chart.options["series"]) == 2
        assert "Max-pressure" in panel.verdict.text
        assert "Max-pressure would have made the same choice" in panel.hint.text


async def test_the_game_at_other_junctions(contexts, small_cfg):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        panel = ctx.game
        ctx.session.apply_config(small_cfg.with_updates(sim={"junction": "linked_crossroads"}))
        ctx.on_config_applied()
        user.find("You vs. agent").click()
        await asyncio.sleep(0.05)
        assert [b.text for b in panel.buttons] == ["West: Switch [←]", "East: Switch [→]"]
        with panel.hint:
            panel.toggle_play()
        panel.on_key("ArrowRight")
        assert panel.game.player.requested == {1}
        ctx.session.apply_config(small_cfg.with_updates(sim={"junction": "pedestrian_crossing"}))
        with panel.hint:
            ctx.on_config_applied()
        assert not panel.playing and len(panel.buttons) == 1
        assert "not the pedestrians'" in panel.rules.text


# ------------------------------------------------------------------ make it yours
@pytest.fixture
def stored(monkeypatch) -> list[str]:
    """Which settings the page wrote to the browser, in order."""
    keys: list[str] = []
    real = app_module.remember_js

    def record(settings, changes) -> str:
        keys.extend(changes)
        return real(settings, changes)

    monkeypatch.setattr(app_module, "remember_js", record)
    return keys


async def test_name_and_colour_of_the_agent_show_up_everywhere(contexts, stored):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        settings = ctx.session.settings
        ctx.tournament.race.tick()  # a race that is on its way must not start over
        race, game = ctx.tournament.race, ctx.game.game
        with ctx.look.name:
            ctx.look.open()
            ctx.look.name.value = "Max-pressure"  # somebody else's name
            ctx.look._on_name()
            assert settings.agent_name == "" and ctx.look.name.error
            ctx.look.name.value = " Speedy "
            ctx.look._on_name()
            ctx.look._on_color(4)
        assert (settings.agent_name, settings.agent_color) == ("Speedy", 4)
        assert stored == ["agent_name", "agent_color"]
        assert ctx.agent_name.text == "Speedy"
        assert ctx.duel.contenders[1].label == "Speedy" and SERIES[4] in ctx.duel.colors
        assert ctx.tournament.race is race and "Speedy" in ctx.tournament.labels
        colors = ctx.tournament.colors
        assert colors["agent"] == SERIES[4] and len(set(colors.values())) == len(colors)
        assert ctx.game.game is game and ctx.game.names[1].text == "Speedy"
        assert ctx.game.verdict.text == "Press Start to play against Speedy."
        ctx.session.run_comparison(2)
        ctx.lab.refresh_results()
        assert ctx.lab.chart_wait.options["series"][0]["name"] == "Speedy"


async def test_light_theme_translates_charts_and_back(contexts, stored):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        chart = ctx.game.chart

        def tooltip() -> str:
            return chart.options["tooltip"]["backgroundColor"]

        dark = tooltip()
        ctx.set_light(True)
        assert ctx.dark_mode.value is False and tooltip() == LIGHT[dark]
        ctx.game.refresh_chart()  # new data keeps the theme
        assert tooltip() == LIGHT[dark]
        ctx.set_light(False)
        assert tooltip() == dark and stored == ["light", "light"]


async def test_the_next_visit_starts_with_the_same_settings(contexts, tmp_path, small_cfg):
    cfg = small_cfg.with_updates(traffic={"scenario": "drawn"})
    settings = Settings(
        light=True,
        config=cfg,
        live_speed=16,
        game_opponent="run:gone",
        game_speed=2,
        game_length=120,
        game_hidden=True,
        games=[GameResult(0, "Speedy", "Crossroads", 120, 5.0, 4.0, 80)],
    )
    session = LabSession(root=tmp_path, job_backend="thread", settings=settings)
    async with user_simulation(root=lambda: app_module.build_page(session)) as user:
        await user.open("/")
        ctx = contexts[0]
        assert session.config == cfg and ctx.dark_mode.value is False
        game = ctx.game
        assert (game.speed, game.length, game._hidden) == (2, 120, True)
        assert game.key == "agent"  # the saved run is gone
        assert ctx.live.speed == 16 and game.table.rows[0]["score"] == 80

        ctx.forget()
        assert settings == Settings() and game.table.rows == []
        assert session.config == cfg  # the running experiment stays
        assert ctx.dark_mode.value is True


async def test_drawing_traffic(contexts, stored):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        lab = ctx.lab
        user.find("Experiment Lab").click()
        await asyncio.sleep(0.05)
        assert not lab.drawing.visible
        lab.inputs[("traffic", "scenario")].set_value("drawn")
        assert lab.drawing.visible
        lab._on_draw(0, [0.0, 0.0])
        assert "needs some cars" in lab.pending.text and not lab.apply_btn.enabled
        curve = [0.5, 3.0, 0.5]
        lab._on_draw(0, curve)
        lab._on_draw(1, [0.0, 0.0])
        assert "a new traffic drawing" in lab.pending.text
        assert "About 50 cars" in lab.drawing_note.text  # 2 arms x 0.12/s x 120 s x 1.75
        with lab.pending:
            lab.apply()
        traffic = ctx.session.config.traffic
        assert traffic.main_curve == tuple(curve) and traffic.side_curve == (0.0, 0.0)
        assert "config" in stored

        lab.inputs[("sim", "junction")].set_value("pedestrian_crossing")
        assert not lab.road.visible and len(lab.editor._props["values"]) == 1


# ------------------------------------------------------------------ learning race
async def until(condition, seconds: float = 20) -> None:
    for _ in range(int(seconds / 0.05)):
        if condition():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("it did not happen in time")


async def test_a_learning_race_from_start_to_adoption(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        panel, mine = ctx.race, ctx.session.agent
        user.find("Learning race").click()
        await until(lambda: panel.start_btn.visible)
        assert not panel.track_card.visible and panel.episodes.value == 4
        panel.slow_switch.set_value(False)
        user.find("Start race").click()
        await until(lambda: panel.race is not None and panel.race.exam is not None)
        assert panel.episodes.value == 10 and ctx.session.agent is mine  # yours is not involved
        await until(lambda: panel.final_card.visible and "best agent" in panel.final_verdict.text)
        race = panel.race
        assert "after 10 of 10 episodes" in panel.verdict.text
        names = [s["name"] for s in panel.chart.options["series"]]
        assert names == [*(e.racer.name for e in race.entries), "Max-pressure"]
        assert not panel.stop_btn.visible and not panel.pause_btn.visible

        panel.watch_again()  # nothing gives the end away before it is reached
        assert panel.head == 0 and not panel.final_card.visible and panel.slow_switch.value
        assert "equally" in panel.verdict.text
        assert all(len(s["data"]) == 1 for s in panel.chart.options["series"][:-1])
        panel.toggle_pause()
        head = panel.head
        await asyncio.sleep(0.6)
        assert panel.head == head
        panel.toggle_pause()
        await until(lambda: panel.head > head)

        with panel.setup:
            panel.adopt(race.entries[0])
        assert ctx.session.agent.episodes_trained == 10
        assert ctx.session.config == race.entries[0].config
        assert panel.race is race and panel.hint.text == ""


async def test_a_race_can_be_changed_and_a_second_visit_finds_it(contexts, sessions):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        panel = contexts[0].race
        user.find("Learning race").click()
        await until(lambda: panel.start_btn.visible)
        with panel.setup:
            panel.add()
            assert len(panel.racers) == 4 and not panel.add_btn.enabled
            assert panel.lineup.value == "Your own line-up" and len(set(panel.slots)) == 4
            panel.remove(0)
            panel.remove(0)
            panel.remove(0)  # two always stay
        assert len(panel.racers) == 2
        await user.should_see("Change this agent")
        slots = list(panel.slots)
        user.find("Start race").click()
        await until(lambda: panel.race is not None and panel.race.exam is not None)
        panel.lineup.set_value("How much should an agent explore?")
        assert len(panel.racers) == 3 and "next race" in panel.hint.text
        assert [e.slot for e in panel.race.entries] == slots

    session = sessions[0]
    async with user_simulation(root=lambda: app_module.build_page(session)) as user:
        await user.open("/")
        again = contexts[1].race
        assert again.race is session.learning_race and again.head == 10
        assert again.slots == slots and again.lineup.value == "Your own line-up"


async def test_impossible_settings_of_a_racer_are_explained(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        panel = contexts[0].race
        user.find("Learning race").click()
        await until(lambda: panel.start_btn.visible)
        with panel.setup:
            panel.edit(0)
        await user.should_see("Change this agent")
        end = next(iter(user.find("Exploration at the end").elements))
        start = next(iter(user.find("Exploration at the start").elements))
        start.set_value(0.1)
        end.set_value(0.5)
        user.find(kind=ui.button, content="Use these settings").click()
        await user.should_see("Exploration can only go down")
        end.set_value(None)
        user.find(kind=ui.button, content="Use these settings").click()
        await user.should_see("Please fill in every number.")
        end.set_value(0.05)
        user.find(kind=ui.button, content="Use these settings").click()
        await asyncio.sleep(0.1)
        assert panel.racers[0].agent["epsilon_start"] == 0.1
        assert panel.lineup.value == "Your own line-up"


# ------------------------------------------------------------------ an easier first visit
async def test_the_lab_starts_with_the_basic_settings(contexts, stored):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        lab = contexts[0].lab
        user.find("Experiment Lab").click()
        await asyncio.sleep(0.05)

        def visible() -> set[tuple[str, str]]:
            return {field for field, el in lab.inputs.items() if el.visible}

        assert visible() == BASIC
        await user.should_see("Training episodes")
        await user.should_not_see("Signal timing & episode")
        await user.should_not_see("Learning rate α")

        # Pending edits of both kinds survive the switch, in the same fields.
        fields = dict(lab.inputs)
        lab.inputs[("traffic", "intensity")].set_value(0.2)
        lab.inputs[("traffic", "scenario")].set_value("drawn")
        lab.advanced.set_value(True)
        assert visible() == lab.inputs.keys() and lab.drawing.visible
        await user.should_see("Signal timing & episode")
        lab.inputs[("agent", "learning_rate")].set_value(0.4)
        lab.advanced.set_value(False)
        assert visible() == BASIC and lab.drawing.visible
        assert lab.inputs == fields
        assert lab.draft["traffic"]["intensity"] == 0.2
        assert (
            lab.draft["agent"]["learning_rate"] == fields[("agent", "learning_rate")].value == 0.4
        )
        assert "Learning rate α: 0.2 → 0.4" in lab.pending.text
        lab.inputs[("traffic", "scenario")].set_value("balanced")
        assert not lab.drawing.visible
        assert stored == ["advanced", "advanced"]


async def test_hidden_settings_never_matter_silently(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        lab = ctx.lab
        # The small experiment of these tests has its own episode length.
        assert "Episode length (s): 120 (default 600)" in lab.hidden_note.text
        ctx.session.apply_config(ExperimentConfig())
        ctx.on_config_applied()
        assert not lab.hidden_note.visible

        for name, sections in PRESETS.items():
            lab.preset.set_value(name)
            changed = {(s, key) for s, values in sections.items() for key in values}
            hidden = {field for field in changed - BASIC if lab.labels[field]}
            for field in lab.inputs:
                assert (f"{lab.labels[field]}: " in lab.hidden_note.text) == (field in hidden)
            assert lab.hidden_note.visible == bool(hidden)
        lab.preset.set_value("Two linked crossroads + strongest agent, maximum green 45 s")
        assert "α schedule: shrinks with visits (default constant)" in lab.hidden_note.text
        lab.advanced.set_value(True)
        assert not lab.hidden_note.visible  # now the fields show it

        # Some settings have no field at all, so they are named either way.
        cfg = ExperimentConfig().with_updates(agent={"queue_bins": (0, 1, 4)})
        ctx.session.apply_config(cfg)
        ctx.on_config_applied()
        assert "without a field on this page: queue bins: [0, 1, 4]" in lab.hidden_note.text


async def test_errors_in_hidden_fields_are_explained(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        lab = contexts[0].lab
        advice = 'Switch on "Show advanced settings" to correct it.'
        lab.inputs[("sim", "max_green")].set_value(5)
        assert '"Maximum green (s, 0 = off)" must be 0' in lab.pending.text
        assert '"Minimum green (s)"' in lab.pending.text and lab.pending.text.endswith(advice)
        assert "text-negative" in lab.pending._classes
        assert not lab.apply_btn.enabled
        lab.advanced.set_value(True)
        assert '"Minimum green (s)"' in lab.pending.text and advice not in lab.pending.text
        lab.advanced.set_value(False)
        lab.revert()
        assert "text-negative" not in lab.pending._classes
        lab.inputs[("agent", "learning_rate_schedule")].set_value("visits")
        lab.inputs[("agent", "learning_rate_min")].set_value(0.9)
        assert '"Shrinking α: minimum" must be at most "Learning rate α"' in lab.pending.text
        lab.revert()
        lab.inputs[("train", "num_episodes")].set_value(None)  # a basic one
        assert lab.pending.text == "Invalid: Training episodes: enter a value"


async def test_advanced_settings_and_the_tour_are_remembered_and_forgotten(contexts, tmp_path):
    settings = Settings(advanced=True, tour_seen=True)
    session = LabSession(root=tmp_path, job_backend="thread", settings=settings)
    async with user_simulation(root=lambda: app_module.build_page(session)) as user:
        await user.open("/")
        ctx = contexts[0]
        learning_rate = ctx.lab.inputs[("agent", "learning_rate")]
        assert ctx.lab.advanced.value and learning_rate.visible
        await user.should_not_see("New here?")
        ctx.forget()
        assert not ctx.lab.advanced.value and not learning_rate.visible
        await user.should_see("New here?")
        assert settings == Settings()


async def test_the_tour_can_be_declined(contexts, stored):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        await user.should_see("New here?")
        user.find("No, thanks").click()
        await user.should_not_see("New here?")
        assert stored == ["tour_seen"] and ctx.session.settings.tour_seen
        assert ctx.tour.index is None and ctx.tour.card._props["target"] == ""


async def test_the_tour_opens_tabs_and_changes_nothing(contexts, stored):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        ctx = contexts[0]
        session, tour, card = ctx.session, ctx.tour, ctx.tour.card
        config, agent, game = session.config, session.agent, ctx.game.game
        ctx.lab.inputs[("traffic", "intensity")].set_value(0.3)
        user.find("Show me around").click()
        await asyncio.sleep(0.05)
        await user.should_not_see("New here?")
        for i, step in enumerate(STEPS):
            assert tour.index == i and tour.count.text == f"Tour · {i + 1} of {len(STEPS)}"
            assert (tour.title.text, tour.text.text) == (step.title, step.text)
            assert ctx.tabs.value == step.tab and card._props["target"] == step.target
            assert tour.back_btn.visible == (i > 0)
            assert tour.next_btn.text == ("Done" if i == len(STEPS) - 1 else "Next")
            tour.move(1)
        assert tour.index is None and card._props["target"] == ""
        tour.move(1)  # a late click
        assert tour.index is None

        user.find(kind=ui.button, content="help_outline").click()  # once more
        await asyncio.sleep(0.05)
        tour.move(1)
        tour.move(-1)
        assert tour.index == 0
        tour.close()
        await user.should_not_see("New here?")

        assert session.config is config and session.agent is agent and ctx.game.game is game
        assert session.live.time == 0 and agent.updates == 0 and session.job is None
        assert not ctx.live.playing and not ctx.game.playing and not ctx.duel.playing
        assert ctx.lab.draft["traffic"]["intensity"] == 0.3
        assert stored == ["tour_seen"]


async def test_every_step_points_at_something_on_its_tab(contexts):
    async with user_simulation(root=app_module.build_page) as user:
        await user.open("/")
        marked = {}
        for element in contexts[0].client.elements.values():
            if "data-tour" in element._props:
                assert element._props["data-tour"] not in marked  # only one each
                marked[element._props["data-tour"]] = element
        for step in STEPS:
            parents = list(marked[step.target].ancestors())
            panels = [e._props["name"] for e in parents if isinstance(e, ui.tab_panel)]
            assert panels == [step.tab] or any(isinstance(e, ui.header) for e in parents)
            assert 1 <= step.text.count(". ") + 1 <= 3
