import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from garage_monitor.gemini_analyzer import GeminiParseError
from garage_monitor.main import (
    STALENESS_MARGIN,
    _check_garage_async,
    _is_night_time,
    _send_usage_report,
    check_garage,
)
from garage_monitor.models import (
    GarageState,
    GarageStatus,
    GeminiAnalysisResult,
    UsageStats,
)


def _make_settings(**overrides):
    defaults = {
        "blink_username": "test@test.com",
        "blink_password": "pass",
        "blink_camera_name": "Garage",
        "analyzer": "gemini",
        "gemini_api_key": "fake-key",
        "gemini_model": "gemini-2.5-flash",
        "confidence_threshold": 0.7,
        "telegram_bot_token": "fake-token",
        "telegram_chat_id": "123",
        "gcp_project_id": "test-project",
        "firestore_collection": "garage_monitor",
        "gemini_cost_alert_threshold": 3.0,
        "telegram_webhook_secret": "test-secret",
        "status_token": "",
        "scheduler_token": "",
        "photo_token": "",
    }
    defaults.update(overrides)
    settings = MagicMock()
    for k, v in defaults.items():
        setattr(settings, k, v)
    return settings


def _setup_mocks(
    mock_store_cls,
    mock_tg_cls,
    mock_gem_cls,
    mock_blink_cls,
    state=None,
    analysis_status=GarageStatus.CLOSED,
    analysis_confidence=0.95,
    analysis_reasoning="Door closed",
    analyze_side_effect=None,
    snapshot_side_effect=None,
):
    store = MagicMock()
    store.get_state.return_value = state
    store.get_blink_credentials.return_value = {"token": "abc"}
    mock_store_cls.return_value = store

    notifier = MagicMock()
    mock_tg_cls.return_value = notifier

    analyzer = MagicMock()
    if analyze_side_effect:
        analyzer.analyze.side_effect = analyze_side_effect
    else:
        analyzer.analyze.return_value = GeminiAnalysisResult(
            status=analysis_status,
            confidence=analysis_confidence,
            reasoning=analysis_reasoning,
        )
    mock_gem_cls.return_value = analyzer

    blink = MagicMock()
    blink.connect = AsyncMock()
    if snapshot_side_effect:
        blink.take_snapshot = AsyncMock(side_effect=snapshot_side_effect)
    else:
        blink.take_snapshot = AsyncMock(return_value=b"jpeg-data")
    blink.get_updated_credentials.return_value = {"token": "refreshed"}
    blink.close = AsyncMock()
    mock_blink_cls.return_value = blink

    return store, notifier, analyzer, blink


class TestCheckGarage:
    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_first_run(self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls):
        store, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        notifier.send_monitor_started.assert_called_once()
        store.save_state.assert_called_once()
        store.save_blink_credentials.assert_called_once()

    @patch("garage_monitor.main._is_night_time", return_value=False)
    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_status_change(self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls, _mock_night):
        """A confident reading different from the current status changes state and notifies."""
        now = datetime.now(timezone.utc)
        store, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.CLOSED,
                last_check_time=now,
                last_change_time=now,
            ),
            analysis_status=GarageStatus.OPEN,
            analysis_confidence=0.9,
            analysis_reasoning="Door raised",
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        notifier.send_status_change.assert_called_once()

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_low_confidence_no_change(self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls):
        now = datetime.now(timezone.utc)
        _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.CLOSED,
                last_check_time=now,
                last_change_time=now,
            ),
            analysis_status=GarageStatus.OPEN,
            analysis_confidence=0.3,
            analysis_reasoning="Too dark",
        )
        notifier = mock_tg_cls.return_value

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        notifier.send_status_change.assert_not_called()

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_no_credentials(self, mock_store_cls, mock_tg_cls, mock_blink_cls):
        store = MagicMock()
        store.get_state.return_value = None
        store.get_blink_credentials.return_value = None
        mock_store_cls.return_value = store

        notifier = MagicMock()
        mock_tg_cls.return_value = notifier

        blink = MagicMock()
        blink.close = AsyncMock()
        mock_blink_cls.return_value = blink

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "NO_CREDENTIALS"
        notifier.send_error_alert.assert_called_once()

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_consecutive_errors_trigger_alert(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        now = datetime.now(timezone.utc)
        _, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.CLOSED,
                last_check_time=now,
                last_change_time=now,
                consecutive_errors=2,
            ),
            analyze_side_effect=RuntimeError("Gemini down"),
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "ERROR"
        notifier.send_error_alert.assert_called_once()


    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.TFLiteAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_tflite_analyzer_used_when_configured(
        self, mock_store_cls, mock_tg_cls, mock_tflite_cls, mock_blink_cls
    ):
        """When analyzer=tflite, TFLiteAnalyzer is used instead of GeminiAnalyzer."""
        store, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_tflite_cls, mock_blink_cls
        )

        result = asyncio.run(_check_garage_async(_make_settings(analyzer="tflite")))

        assert result == "OK"
        mock_tflite_cls.assert_called_once()
        notifier.send_monitor_started.assert_called_once()


class TestStillOpenReminder:
    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_still_open_sends_reminder(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        """Garage aperto da 15+ min -> reminder inviato."""
        now = datetime.now(timezone.utc)
        _, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.OPEN,
                last_check_time=now - timedelta(minutes=5),
                last_change_time=now - timedelta(minutes=20),
                last_reminder_time=None,
            ),
            analysis_status=GarageStatus.OPEN,
            analysis_confidence=0.9,
            analysis_reasoning="Door open",
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        notifier.send_still_open_reminder.assert_called_once()
        call_args = notifier.send_still_open_reminder.call_args
        assert call_args[0][0] >= 20  # minutes_open

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_still_open_no_reminder_too_soon_since_last(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        """Garage aperto da 20 min, ultimo reminder 10 min fa -> nessun reminder."""
        now = datetime.now(timezone.utc)
        _, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.OPEN,
                last_check_time=now - timedelta(minutes=5),
                last_change_time=now - timedelta(minutes=20),
                last_reminder_time=now - timedelta(minutes=10),
            ),
            analysis_status=GarageStatus.OPEN,
            analysis_confidence=0.9,
            analysis_reasoning="Door open",
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        notifier.send_still_open_reminder.assert_not_called()

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_still_open_no_reminder_before_interval(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        """Garage aperto da 5 min -> nessun reminder (< 15 min dall'apertura)."""
        now = datetime.now(timezone.utc)
        _, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.OPEN,
                last_check_time=now - timedelta(minutes=5),
                last_change_time=now - timedelta(minutes=5),
                last_reminder_time=None,
            ),
            analysis_status=GarageStatus.OPEN,
            analysis_confidence=0.9,
            analysis_reasoning="Door open",
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        notifier.send_still_open_reminder.assert_not_called()

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_still_open_no_reminder_after_max(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        """Garage aperto da 65 min -> nessun reminder (> MAX_REMINDER_MINUTES)."""
        now = datetime.now(timezone.utc)
        _, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.OPEN,
                last_check_time=now - timedelta(minutes=5),
                last_change_time=now - timedelta(minutes=65),
                last_reminder_time=now - timedelta(minutes=20),
            ),
            analysis_status=GarageStatus.OPEN,
            analysis_confidence=0.9,
            analysis_reasoning="Door open",
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        notifier.send_still_open_reminder.assert_not_called()

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_reminder_resets_on_close(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        """Garage si chiude -> last_reminder_time torna a None."""
        now = datetime.now(timezone.utc)
        store, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.OPEN,
                last_check_time=now - timedelta(minutes=5),
                last_change_time=now - timedelta(minutes=20),
                last_reminder_time=now - timedelta(minutes=5),
            ),
            analysis_status=GarageStatus.CLOSED,
            analysis_confidence=0.95,
            analysis_reasoning="Door closed",
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        notifier.send_status_change.assert_called_once()
        saved_state = store.save_state.call_args[0][0]
        assert saved_state.last_reminder_time is None


class TestConfigErrorThreshold:
    """Config/parse errors (camera-not-found, Gemini parse) only alert after
    MAX_CONSECUTIVE_ERRORS, so a single transient hiccup doesn't notify."""

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_camera_not_found_no_alert_before_threshold(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        """A single camera-not-found (transient) increments the counter but does not alert."""
        now = datetime.now(timezone.utc)
        store, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.CLOSED,
                last_check_time=now,
                last_change_time=now,
            ),
            snapshot_side_effect=ValueError("Camera 'X' not found"),
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "CONFIG_ERROR"
        notifier.send_error_alert.assert_not_called()
        saved_state = store.save_state.call_args[0][0]
        assert saved_state.consecutive_errors == 1

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_camera_not_found_alerts_after_threshold(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        """The 3rd consecutive camera-not-found triggers the alert."""
        now = datetime.now(timezone.utc)
        _, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.CLOSED,
                last_check_time=now,
                last_change_time=now,
                consecutive_errors=2,
            ),
            snapshot_side_effect=ValueError("Camera 'X' not found"),
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "CONFIG_ERROR"
        notifier.send_error_alert.assert_called_once()
        msg = notifier.send_error_alert.call_args[0][0]
        assert "Camera non trovata" in msg

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_gemini_parse_error_no_alert_before_threshold(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        now = datetime.now(timezone.utc)
        _, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.CLOSED,
                last_check_time=now,
                last_change_time=now,
            ),
            analyze_side_effect=GeminiParseError("Bad JSON"),
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "CONFIG_ERROR"
        notifier.send_error_alert.assert_not_called()

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_gemini_parse_error_alerts_after_threshold(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        now = datetime.now(timezone.utc)
        _, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.CLOSED,
                last_check_time=now,
                last_change_time=now,
                consecutive_errors=2,
            ),
            analyze_side_effect=GeminiParseError("Bad JSON"),
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "CONFIG_ERROR"
        notifier.send_error_alert.assert_called_once()
        msg = notifier.send_error_alert.call_args[0][0]
        assert "Gemini" in msg


class TestUsageReport:
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_report_action_sends_usage(self, mock_store_cls, mock_tg_cls):
        store = MagicMock()
        store.get_usage_stats.return_value = UsageStats(
            period="2026_03",
            function_invocations=1440,
            gemini_calls=1440,
            gemini_input_tokens=72000,
            gemini_output_tokens=14400,
            firestore_reads=4320,
            firestore_writes=2880,
        )
        mock_store_cls.return_value = store

        notifier = MagicMock()
        mock_tg_cls.return_value = notifier

        _send_usage_report(_make_settings())

        notifier.send_usage_report.assert_called_once()
        store.increment_usage.assert_called_once()

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_usage_tracking_incremented(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        now = datetime.now(timezone.utc)
        store, _, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.CLOSED,
                last_check_time=now,
                last_change_time=now,
            ),
        )
        # Set non-zero tokens so Gemini usage is tracked
        mock_gem_cls.return_value.analyze.return_value = GeminiAnalysisResult(
            status=GarageStatus.CLOSED,
            confidence=0.95,
            reasoning="Door closed",
            input_tokens=100,
            output_tokens=20,
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        store.increment_usage.assert_called_once()
        call_kwargs = store.increment_usage.call_args
        assert call_kwargs[1]["function_invocations"] == 1
        assert call_kwargs[1]["gemini_calls"] == 1

    @patch("garage_monitor.main.Settings")
    @patch("garage_monitor.main.FirestoreStore")
    @patch("garage_monitor.main.TelegramNotifier")
    def test_check_garage_routes_report(
        self, mock_tg_cls, mock_store_cls, mock_settings_cls
    ):
        mock_settings_cls.return_value = _make_settings()
        store = MagicMock()
        store.get_usage_stats.return_value = UsageStats(period="2026_03")
        mock_store_cls.return_value = store
        mock_tg_cls.return_value = MagicMock()

        request = MagicMock()
        request.args = {"action": "report"}

        result_text, status_code = check_garage(request)

        assert result_text == "REPORT_SENT"
        assert status_code == 200


class TestStalenessDetection:
    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_stale_check_sends_alert(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        """last_check 15+ min ago -> staleness alert sent."""
        now = datetime.now(timezone.utc)
        _, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.CLOSED,
                last_check_time=now - timedelta(minutes=15),
                last_change_time=now - timedelta(hours=1),
            ),
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        # Staleness alert was sent via send_error_alert
        alert_calls = [
            call for call in notifier.send_error_alert.call_args_list
            if "Possibile interruzione" in call[0][0]
        ]
        assert len(alert_calls) == 1
        assert "15 minuti fa" in alert_calls[0][0][0]

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_fresh_check_no_alert(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        """last_check 4 min ago -> no staleness alert."""
        now = datetime.now(timezone.utc)
        _, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.CLOSED,
                last_check_time=now - timedelta(minutes=4),
                last_change_time=now - timedelta(hours=1),
            ),
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        # No staleness alert
        for call in notifier.send_error_alert.call_args_list:
            assert "Possibile interruzione" not in call[0][0]

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_first_run_no_staleness_check(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        """state is None (first run) -> no staleness check."""
        _, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=None,
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        notifier.send_error_alert.assert_not_called()

class TestNightAlert:
    @patch("garage_monitor.main._is_night_time", return_value=True)
    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_open_at_night_sends_night_alert(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls, _mock_night
    ):
        """Garage opens at night -> send_night_alert called instead of send_status_change."""
        now = datetime.now(timezone.utc)
        _, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.CLOSED,
                last_check_time=now,
                last_change_time=now,
            ),
            analysis_status=GarageStatus.OPEN,
            analysis_confidence=0.9,
            analysis_reasoning="Door raised",
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        notifier.send_night_alert.assert_called_once()
        call_kwargs = notifier.send_night_alert.call_args[1]
        assert call_kwargs["confidence"] == 0.9
        assert call_kwargs["reasoning"] == "Door raised"
        notifier.send_status_change.assert_not_called()

    @patch("garage_monitor.main._is_night_time", return_value=False)
    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_open_during_day_sends_status_change(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls, _mock_night
    ):
        """Garage opens during day -> send_status_change called (not night_alert)."""
        now = datetime.now(timezone.utc)
        _, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.CLOSED,
                last_check_time=now,
                last_change_time=now,
            ),
            analysis_status=GarageStatus.OPEN,
            analysis_confidence=0.9,
            analysis_reasoning="Door raised",
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        notifier.send_status_change.assert_called_once()
        notifier.send_night_alert.assert_not_called()


class TestFinalWarning:
    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_final_warning_sent_after_60_min(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        """Garage open >60 min, final warning not yet sent -> send_final_warning called."""
        now = datetime.now(timezone.utc)
        store, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.OPEN,
                last_check_time=now - timedelta(minutes=5),
                last_change_time=now - timedelta(minutes=65),
                last_reminder_time=now - timedelta(minutes=20),
                last_final_warning_sent=False,
            ),
            analysis_status=GarageStatus.OPEN,
            analysis_confidence=0.9,
            analysis_reasoning="Door open",
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        notifier.send_final_warning.assert_called_once()
        call_args = notifier.send_final_warning.call_args[0]
        assert call_args[0] >= 65  # minutes_open
        # Flag is set to True
        saved_state = store.save_state.call_args[0][0]
        assert saved_state.last_final_warning_sent is True

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_final_warning_not_duplicated(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        """Garage open >60 min, final warning already sent -> no duplicate."""
        now = datetime.now(timezone.utc)
        _, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.OPEN,
                last_check_time=now - timedelta(minutes=5),
                last_change_time=now - timedelta(minutes=65),
                last_reminder_time=now - timedelta(minutes=20),
                last_final_warning_sent=True,
            ),
            analysis_status=GarageStatus.OPEN,
            analysis_confidence=0.9,
            analysis_reasoning="Door open",
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        notifier.send_final_warning.assert_not_called()

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_final_warning_resets_on_close(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        """Garage closes -> last_final_warning_sent resets to False."""
        now = datetime.now(timezone.utc)
        store, notifier, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.OPEN,
                last_check_time=now - timedelta(minutes=5),
                last_change_time=now - timedelta(minutes=70),
                last_reminder_time=now - timedelta(minutes=20),
                last_final_warning_sent=True,
            ),
            analysis_status=GarageStatus.CLOSED,
            analysis_confidence=0.95,
            analysis_reasoning="Door closed",
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        saved_state = store.save_state.call_args[0][0]
        assert saved_state.last_final_warning_sent is False


class TestEventHistory:
    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_status_change_logs_event(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        """Status change -> store.save_event called with correct data."""
        now = datetime.now(timezone.utc)
        store, _, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.CLOSED,
                last_check_time=now,
                last_change_time=now - timedelta(minutes=30),
            ),
            analysis_status=GarageStatus.OPEN,
            analysis_confidence=0.9,
            analysis_reasoning="Door raised",
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        store.save_event.assert_called_once()
        event = store.save_event.call_args[0][0]
        assert event["old_status"] == "closed"
        assert event["new_status"] == "open"
        assert event["confidence"] == 0.9
        assert event["reasoning"] == "Door raised"
        assert "timestamp" in event
        assert "expire_at" in event

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_close_event_has_duration(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        """Close event -> duration_seconds is calculated."""
        now = datetime.now(timezone.utc)
        store, _, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.OPEN,
                last_check_time=now - timedelta(minutes=5),
                last_change_time=now - timedelta(minutes=30),
            ),
            analysis_status=GarageStatus.CLOSED,
            analysis_confidence=0.95,
            analysis_reasoning="Door closed",
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        store.save_event.assert_called_once()
        event = store.save_event.call_args[0][0]
        assert event["new_status"] == "closed"
        assert event["duration_seconds"] is not None
        assert event["duration_seconds"] >= 30 * 60  # at least 30 min in seconds

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_open_event_no_duration(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        """Open event -> duration_seconds is None."""
        now = datetime.now(timezone.utc)
        store, _, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.CLOSED,
                last_check_time=now,
                last_change_time=now,
            ),
            analysis_status=GarageStatus.OPEN,
            analysis_confidence=0.9,
            analysis_reasoning="Door raised",
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        store.save_event.assert_called_once()
        event = store.save_event.call_args[0][0]
        assert event["new_status"] == "open"
        assert event["duration_seconds"] is None

    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_no_event_on_same_status(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls
    ):
        """No status change -> no event saved."""
        now = datetime.now(timezone.utc)
        store, _, _, _ = _setup_mocks(
            mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls,
            state=GarageState(
                current_status=GarageStatus.CLOSED,
                last_check_time=now,
                last_change_time=now,
            ),
            analysis_status=GarageStatus.CLOSED,
            analysis_confidence=0.95,
            analysis_reasoning="Door closed",
        )

        result = asyncio.run(_check_garage_async(_make_settings()))

        assert result == "OK"
        store.save_event.assert_not_called()


class TestStatusEndpoint:
    """GET ?action=status: read-only state for Home Assistant."""

    def _request(self, auth=None):
        request = MagicMock()
        request.content_type = None
        request.args = {"action": "status"}
        request.headers = {"Authorization": auth} if auth is not None else {}
        return request

    @patch("garage_monitor.main.Settings")
    @patch("garage_monitor.main.FirestoreStore")
    def test_disabled_without_token(self, mock_store_cls, mock_settings_cls):
        mock_settings_cls.return_value = _make_settings(status_token="")
        result = check_garage(self._request("Bearer anything"))
        assert result == ("STATUS_DISABLED", 403)
        mock_store_cls.assert_not_called()

    @patch("garage_monitor.main.Settings")
    @patch("garage_monitor.main.FirestoreStore")
    @pytest.mark.parametrize("auth", [None, "", "Bearer wrong", "tok-123", "Basic tok-123"])
    def test_rejects_wrong_token(self, mock_store_cls, mock_settings_cls, auth):
        mock_settings_cls.return_value = _make_settings(status_token="tok-123")
        result = check_garage(self._request(auth))
        assert result == ("INVALID_TOKEN", 403)
        mock_store_cls.assert_not_called()

    @patch("garage_monitor.main.Settings")
    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_returns_state_without_side_effects(
        self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls, mock_settings_cls
    ):
        import json

        mock_settings_cls.return_value = _make_settings(status_token="tok-123")
        now = datetime.now(timezone.utc)
        store = MagicMock()
        store.get_state.return_value = GarageState(
            current_status=GarageStatus.OPEN,
            last_check_time=now - timedelta(minutes=3),
            last_change_time=now - timedelta(minutes=20),
            consecutive_errors=0,
        )
        store.get_usage_stats.return_value = UsageStats(period="2026_12")
        mock_store_cls.return_value = store

        body, status_code, headers = check_garage(self._request("Bearer tok-123"))

        assert status_code == 200
        assert headers["Content-Type"] == "application/json"
        data = json.loads(body)
        assert data["status"] == "open"
        assert data["stale"] is False
        assert data["consecutive_errors"] == 0
        assert data["muted_until"] is None
        assert data["last_check"] is not None and data["last_change"] is not None
        # read-only: no snapshot, no AI, no Telegram, no writes
        mock_blink_cls.assert_not_called()
        mock_gem_cls.assert_not_called()
        mock_tg_cls.assert_not_called()
        store.save_state.assert_not_called()
        store.increment_usage.assert_not_called()
        store.save_event.assert_not_called()

    @patch("garage_monitor.main.Settings")
    @patch("garage_monitor.main.FirestoreStore")
    def test_status_includes_month_usage(self, mock_store_cls, mock_settings_cls):
        import json

        mock_settings_cls.return_value = _make_settings(status_token="tok-123")
        store = MagicMock()
        store.get_state.return_value = GarageState(current_status=GarageStatus.CLOSED)
        store.get_usage_stats.return_value = UsageStats(
            period="2026_12", gemini_calls=12, gemini_input_tokens=3000, gemini_output_tokens=400
        )
        mock_store_cls.return_value = store

        body, status_code, _ = check_garage(self._request("Bearer tok-123"))

        data = json.loads(body)
        assert status_code == 200
        assert data["usage"] == {
            "period": "2026_12",
            "gemini_calls": 12,
            "gemini_input_tokens": 3000,
            "gemini_output_tokens": 400,
            "analyzer": "gemini",
        }
        for key in ("status", "last_check", "last_change", "consecutive_errors", "muted_until", "stale"):
            assert key in data
        # period queried like increment_usage writes it
        store.get_usage_stats.assert_called_once_with(datetime.now(timezone.utc).strftime("%Y_%m"))
        store.increment_usage.assert_not_called()

    @patch("garage_monitor.main.Settings")
    @patch("garage_monitor.main.FirestoreStore")
    def test_status_usage_read_failure_keeps_status(self, mock_store_cls, mock_settings_cls):
        import json

        mock_settings_cls.return_value = _make_settings(status_token="tok-123")
        store = MagicMock()
        store.get_state.return_value = GarageState(current_status=GarageStatus.OPEN)
        store.get_usage_stats.side_effect = RuntimeError("firestore down")
        mock_store_cls.return_value = store

        body, status_code, _ = check_garage(self._request("Bearer tok-123"))

        data = json.loads(body)
        assert status_code == 200
        assert data["usage"] is None
        assert data["status"] == "open"
        for key in ("last_check", "last_change", "consecutive_errors", "muted_until", "stale"):
            assert key in data

    @patch("garage_monitor.main.Settings")
    @patch("garage_monitor.main.FirestoreStore")
    def test_stale_when_last_check_old(self, mock_store_cls, mock_settings_cls):
        import json

        mock_settings_cls.return_value = _make_settings(status_token="tok-123")
        store = MagicMock()
        store.get_state.return_value = GarageState(
            current_status=GarageStatus.CLOSED,
            last_check_time=datetime.now(timezone.utc) - timedelta(minutes=STALENESS_MARGIN + 5),
        )
        store.get_usage_stats.return_value = UsageStats(period="2026_12")
        mock_store_cls.return_value = store

        body, status_code, _ = check_garage(self._request("Bearer tok-123"))

        assert status_code == 200
        assert json.loads(body)["stale"] is True

    @patch("garage_monitor.main.Settings")
    @patch("garage_monitor.main.FirestoreStore")
    def test_no_state_yet(self, mock_store_cls, mock_settings_cls):
        import json

        mock_settings_cls.return_value = _make_settings(status_token="tok-123")
        store = MagicMock()
        store.get_state.return_value = None
        store.get_usage_stats.return_value = UsageStats(period="2026_12")
        mock_store_cls.return_value = store

        body, status_code, _ = check_garage(self._request("Bearer tok-123"))

        data = json.loads(body)
        assert status_code == 200
        assert data["status"] == "unknown"
        assert data["stale"] is True
        assert data["last_check"] is None


class TestSchedulerToken:
    """Checks and reports require X-Scheduler-Token when GM_SCHEDULER_TOKEN is set."""

    def _request(self, action=None, token=None):
        request = MagicMock()
        request.content_type = None
        request.args = {"action": action} if action else {}
        request.headers = {"X-Scheduler-Token": token} if token is not None else {}
        return request

    @patch("garage_monitor.main._check_garage_async", new_callable=AsyncMock)
    @patch("garage_monitor.main.Settings")
    @pytest.mark.parametrize("token", [None, "", "wrong"])
    def test_check_refused_without_valid_token(self, mock_settings_cls, mock_check, token):
        mock_settings_cls.return_value = _make_settings(scheduler_token="sched-1")
        assert check_garage(self._request(token=token)) == ("UNAUTHORIZED", 403)
        mock_check.assert_not_called()

    @patch("garage_monitor.main._check_garage_async", new_callable=AsyncMock)
    @patch("garage_monitor.main.Settings")
    def test_check_runs_with_valid_token(self, mock_settings_cls, mock_check):
        mock_settings_cls.return_value = _make_settings(scheduler_token="sched-1")
        mock_check.return_value = "OK"
        assert check_garage(self._request(token="sched-1")) == ("OK", 200)
        mock_check.assert_called_once()

    @patch("garage_monitor.main._send_usage_report")
    @patch("garage_monitor.main.Settings")
    def test_report_refused_without_token(self, mock_settings_cls, mock_report):
        mock_settings_cls.return_value = _make_settings(scheduler_token="sched-1")
        assert check_garage(self._request(action="report")) == ("UNAUTHORIZED", 403)
        mock_report.assert_not_called()

    @patch("garage_monitor.main._check_garage_async", new_callable=AsyncMock)
    @patch("garage_monitor.main.Settings")
    def test_legacy_open_when_token_not_set(self, mock_settings_cls, mock_check):
        mock_settings_cls.return_value = _make_settings(scheduler_token="")
        mock_check.return_value = "OK"
        assert check_garage(self._request()) == ("OK", 200)

    @patch("garage_monitor.main.Settings")
    @patch("garage_monitor.main.FirestoreStore")
    def test_status_does_not_need_scheduler_token(self, mock_store_cls, mock_settings_cls):
        mock_settings_cls.return_value = _make_settings(scheduler_token="sched-1", status_token="tok-123")
        store = MagicMock()
        store.get_state.return_value = None
        store.get_usage_stats.return_value = UsageStats(period="2026_12")
        mock_store_cls.return_value = store
        request = MagicMock()
        request.content_type = None
        request.args = {"action": "status"}
        request.headers = {"Authorization": "Bearer tok-123"}
        _, status_code, _ = check_garage(request)
        assert status_code == 200


def test_settings_without_blink_password(monkeypatch):
    from garage_monitor.config import Settings

    for key in ["GM_BLINK_PASSWORD"]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GM_BLINK_USERNAME", "u@example.com")
    monkeypatch.setenv("GM_TELEGRAM_BOT_TOKEN", "t")
    monkeypatch.setenv("GM_TELEGRAM_CHAT_ID", "1")
    monkeypatch.setenv("GM_GCP_PROJECT_ID", "p")
    settings = Settings()
    assert settings.blink_password == ""
    assert settings.scheduler_token == ""



class TestPhotoEndpoint:
    """GET ?action=photo: a fresh snapshot as JPEG, like the /foto bot command (pareti-parlanti iPad)."""

    def _request(self, auth=None):
        request = MagicMock()
        request.content_type = None
        request.args = {"action": "photo"}
        request.headers = {"Authorization": auth} if auth is not None else {}
        return request

    def _blink(self, mock_blink_cls, snapshot=b"\xff\xd8jpg", error=None):
        blink = MagicMock()
        blink.connect = AsyncMock()
        blink.take_fresh_snapshot = AsyncMock(return_value=(snapshot, 1795007076), side_effect=error)
        blink.get_updated_credentials.return_value = {"token": "new"}
        blink.close = AsyncMock()
        mock_blink_cls.return_value = blink
        return blink

    @patch("garage_monitor.main.Settings")
    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.FirestoreStore")
    def test_disabled_without_token(self, mock_store_cls, mock_blink_cls, mock_settings_cls):
        mock_settings_cls.return_value = _make_settings(photo_token="")
        assert check_garage(self._request("Bearer anything")) == ("PHOTO_DISABLED", 403)
        mock_blink_cls.assert_not_called()
        mock_store_cls.assert_not_called()

    @patch("garage_monitor.main.Settings")
    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.FirestoreStore")
    @pytest.mark.parametrize("auth", [None, "", "Bearer wrong", "ph-123", "Basic ph-123", "Bearer tok-123"])
    def test_rejects_wrong_token(self, mock_store_cls, mock_blink_cls, mock_settings_cls, auth):
        mock_settings_cls.return_value = _make_settings(photo_token="ph-123", status_token="tok-123")
        assert check_garage(self._request(auth)) == ("INVALID_TOKEN", 403)
        mock_blink_cls.assert_not_called()
        mock_store_cls.assert_not_called()

    @patch("garage_monitor.main.Settings")
    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.GeminiAnalyzer")
    @patch("garage_monitor.main.TelegramNotifier")
    @patch("garage_monitor.main.FirestoreStore")
    def test_returns_fresh_snapshot(self, mock_store_cls, mock_tg_cls, mock_gem_cls, mock_blink_cls, mock_settings_cls):
        mock_settings_cls.return_value = _make_settings(photo_token="ph-123", scheduler_token="sched")
        store = MagicMock()
        store.get_blink_credentials.return_value = {"token": "old"}
        mock_store_cls.return_value = store
        blink = self._blink(mock_blink_cls)

        result = check_garage(self._request("Bearer ph-123"))

        assert result == (b"\xff\xd8jpg", 200, {"Content-Type": "image/jpeg", "Cache-Control": "no-store",
                                                 "X-Photo-Ts": "1795007076"})
        blink.connect.assert_awaited_once_with({"token": "old"})
        blink.take_fresh_snapshot.assert_awaited_once_with("Garage")
        store.save_blink_credentials.assert_called_once_with({"token": "new"})
        blink.close.assert_awaited_once()
        # only the snapshot: no analysis, no Telegram, no state written
        mock_gem_cls.assert_not_called()
        mock_tg_cls.assert_not_called()
        store.save_state.assert_not_called()
        store.save_event.assert_not_called()
        store.increment_usage.assert_not_called()

    @patch("garage_monitor.main.Settings")
    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.FirestoreStore")
    def test_no_credentials(self, mock_store_cls, mock_blink_cls, mock_settings_cls):
        mock_settings_cls.return_value = _make_settings(photo_token="ph-123")
        store = MagicMock()
        store.get_blink_credentials.return_value = None
        mock_store_cls.return_value = store
        blink = self._blink(mock_blink_cls)
        assert check_garage(self._request("Bearer ph-123")) == ("NO_CREDENTIALS", 503)
        blink.take_fresh_snapshot.assert_not_awaited()

    @patch("garage_monitor.main.Settings")
    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.FirestoreStore")
    def test_blink_error(self, mock_store_cls, mock_blink_cls, mock_settings_cls):
        mock_settings_cls.return_value = _make_settings(photo_token="ph-123")
        store = MagicMock()
        store.get_blink_credentials.return_value = {"token": "old"}
        mock_store_cls.return_value = store
        blink = self._blink(mock_blink_cls, error=RuntimeError("secret detail"))
        assert check_garage(self._request("Bearer ph-123")) == ("PHOTO_ERROR", 502)
        blink.close.assert_awaited_once()
        store.save_blink_credentials.assert_not_called()

    @patch("garage_monitor.main.Settings")
    @patch("garage_monitor.main.BlinkClient")
    @patch("garage_monitor.main.FirestoreStore")
    def test_stale_photo(self, mock_store_cls, mock_blink_cls, mock_settings_cls):
        """Blink still shows the previous thumbnail: no old photo passed off as new."""
        from garage_monitor.blink_client import StalePhotoError

        mock_settings_cls.return_value = _make_settings(photo_token="ph-123")
        store = MagicMock()
        store.get_blink_credentials.return_value = {"token": "old"}
        mock_store_cls.return_value = store
        blink = self._blink(mock_blink_cls, error=StalePhotoError("thumbnail unchanged"))
        assert check_garage(self._request("Bearer ph-123")) == ("PHOTO_STALE", 502)
        blink.close.assert_awaited_once()
