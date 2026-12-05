import os
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def test_image_path():
    return os.path.join(PROJECT_ROOT, "tests", "fixtures", "test_image.png")


@pytest.fixture
def gold_template_path():
    return os.path.join(PROJECT_ROOT, "src", "lol_highlight", "assets", "templates", "lolGoldUI.png")


@pytest.fixture
def minion_template_path():
    return os.path.join(PROJECT_ROOT, "src", "lol_highlight", "assets", "templates", "minionCountUI.png")
