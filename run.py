from pathlib import Path
import sys

from streamlit.web import cli as stcli


if __name__ == "__main__":
    app_path = Path(__file__).parent / "app" / "main.py"
    sys.argv = ["streamlit", "run", str(app_path)]
    raise SystemExit(stcli.main())
