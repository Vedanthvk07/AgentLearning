import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from dotenv import load_dotenv

load_dotenv()  # conftest loads before any shopassist import, so read .env here for needs_key

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def mcp_url(tmp_path_factory):
    """Seed a temp DB and run the real orders MCP server on a free port."""
    db = tmp_path_factory.mktemp("shop") / "shop.db"
    subprocess.run([sys.executable, ROOT / "scripts/seed_db.py", "--db", db], check=True, capture_output=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "SHOP_DB": str(db), "ORDERS_MCP_PORT": str(port)}
    proc = subprocess.Popen([sys.executable, ROOT / "servers/orders_mcp.py"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
            break
        except OSError:
            time.sleep(0.2)
    else:
        proc.kill()
        pytest.fail("MCP server did not start")
    yield f"http://127.0.0.1:{port}/mcp"
    proc.kill()
    proc.wait()


needs_key = pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
