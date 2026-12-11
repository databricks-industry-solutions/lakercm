"""Running the migrations at boot must not silence the app's loggers.

The reviewer app applies its Alembic migrations in-process at boot
(main._run_alembic_upgrade). migrations/env.py called
logging.config.fileConfig(alembic.ini) every time. fileConfig disables every
logger that already exists unless told otherwise, and alembic.ini sets the root
logger to WARN, so after boot every module logger the app had created at import
was disabled. Warnings such as "analytics start_update(...) failed" never
reached the app logs, which showed only the boot prints that bypass logging.

The fileConfig half runs in a subprocess: fileConfig closes every handler in
the process, pytest's own included.

Run from reviewer_app/ as the working directory:
  python3 -m unittest tests.test_migration_logging
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
INI = APP / "migrations" / "alembic.ini"

_PROBE = textwrap.dedent("""
    import logging, logging.config, sys
    app_logger = logging.getLogger("services.pipeline_trigger")
    kwargs = {} if sys.argv[2] == "default" else {"disable_existing_loggers": False}
    logging.config.fileConfig(sys.argv[1], **kwargs)
    print(app_logger.disabled)
    """)


def _disabled_after_fileconfig(mode: str) -> bool:
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, str(INI), mode],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return out == "True"


class TestAlembicIniLogging(unittest.TestCase):
    def test_the_default_fileconfig_disables_loggers_that_already_exist(self):
        # The hazard itself. If this starts failing, fileConfig's default
        # changed and the guard below can be reconsidered.
        self.assertTrue(_disabled_after_fileconfig("default"))

    def test_keeping_existing_loggers_leaves_them_enabled(self):
        self.assertFalse(_disabled_after_fileconfig("keep"))


class TestTheAppKeepsItsLogging(unittest.TestCase):
    def test_env_applies_the_ini_only_when_alembic_owns_the_process(self):
        env = (APP / "migrations" / "env.py").read_text()
        self.assertIn('config.attributes.get(\n    "configure_logger", True\n)', env)
        self.assertIn("disable_existing_loggers=False", env)

    def test_the_app_tells_env_to_leave_logging_alone(self):
        main = (APP / "main.py").read_text()
        run = main.split("def _run_alembic_upgrade", 1)[1].split("\ndef ", 1)[0]
        configured = run.index('cfg.attributes["configure_logger"] = False')
        upgraded = run.index("alembic_command.upgrade(cfg")
        self.assertLess(configured, upgraded)


if __name__ == "__main__":
    unittest.main()
