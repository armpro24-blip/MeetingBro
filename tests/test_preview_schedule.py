from unittest import TestCase

from meetingbro.session.preview_schedule import PreviewSchedule


class PreviewScheduleTests(TestCase):
    def test_lag_alone_backs_off_without_memory_telemetry(self):
        schedule = PreviewSchedule()
        self.assertFalse(schedule.should_skip(0, None))
        self.assertTrue(schedule.should_skip(1, None))
        self.assertFalse(PreviewSchedule().should_skip(0, None))
        self.assertEqual(
            [schedule.should_skip(lag, None) for lag in (0, 0.5, 0, 0, 0.25)],
            [True, True, True, True, False],
        )

    def test_memory_pressure_requires_sustained_recovery(self):
        schedule = PreviewSchedule()
        self.assertEqual(
            [schedule.should_skip(0, load) for load in (85, 90, 80, 80, 85, 80, 80, 80)],
            [False, True, True, True, True, True, True, False],
        )

    def test_missing_memory_readings_do_not_latch_old_pressure(self):
        schedule = PreviewSchedule()
        self.assertEqual(
            [schedule.should_skip(0, load) for load in (95, None, None, None)],
            [True, True, True, False],
        )
