"""Shared pytest fixtures and test configuration."""

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch
from typing import Dict, Any, Generator

import pytest


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as temp_path:
        yield Path(temp_path)


@pytest.fixture
def temp_file(temp_dir: Path) -> Path:
    """Create a temporary file in the temp directory."""
    temp_file_path = temp_dir / "test_file.txt"
    temp_file_path.write_text("test content")
    return temp_file_path


@pytest.fixture
def mock_config() -> Dict[str, Any]:
    """Provide a mock configuration dictionary."""
    return {
        "name": "test_env",
        "physics_engine": "physx",
        "num_envs": 4,
        "sim": {
            "dt": 0.01667,
            "substeps": 2,
            "physx": {
                "solver_type": 1,
                "num_threads": 4,
            }
        },
        "task": {
            "randomize": False,
            "randomization_params": {},
        }
    }


@pytest.fixture
def mock_omegaconf():
    """Mock OmegaConf for configuration testing."""
    with patch('omegaconf.OmegaConf') as mock_omega:
        mock_omega.create.return_value = MagicMock()
        mock_omega.load.return_value = MagicMock()
        yield mock_omega


@pytest.fixture
def mock_hydra():
    """Mock Hydra for configuration testing."""
    with patch('hydra.initialize') as mock_init, \
         patch('hydra.compose') as mock_compose:
        mock_compose.return_value = MagicMock()
        yield {'initialize': mock_init, 'compose': mock_compose}


@pytest.fixture
def mock_redis():
    """Mock Redis connection for testing."""
    with patch('redis.Redis') as mock_redis_class:
        mock_redis = MagicMock()
        mock_redis_class.return_value = mock_redis
        yield mock_redis


@pytest.fixture
def mock_rl_games():
    """Mock RL-Games components for testing."""
    with patch('rl_games.torch_runner.Runner') as mock_runner:
        mock_runner_instance = MagicMock()
        mock_runner.return_value = mock_runner_instance
        yield mock_runner_instance


@pytest.fixture
def sample_robot_config() -> Dict[str, Any]:
    """Provide sample robot configuration for testing."""
    return {
        "robot_name": "ur10",
        "dof": 6,
        "joints": ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                  "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
        "limits": {
            "joint_pos": [[-6.28, 6.28]] * 6,
            "joint_vel": [[-3.15, 3.15]] * 6,
        }
    }


@pytest.fixture
def mock_isaac_sim():
    """Mock Isaac Sim simulation components."""
    mock_sim = MagicMock()
    mock_sim.is_playing.return_value = True
    mock_sim.get_physics_dt.return_value = 0.01667
    mock_sim.get_stage.return_value = MagicMock()
    
    with patch('omni.isaac.core.simulation_context.SimulationContext', 
               return_value=mock_sim):
        yield mock_sim


@pytest.fixture
def mock_world():
    """Mock Isaac Sim World for testing."""
    mock_world_instance = MagicMock()
    mock_world_instance.scene = MagicMock()
    mock_world_instance.get_physics_dt.return_value = 0.01667
    
    with patch('omni.isaac.core.world.World', return_value=mock_world_instance):
        yield mock_world_instance


@pytest.fixture
def env_vars() -> Generator[None, None, None]:
    """Set up test environment variables."""
    test_vars = {
        'ISAAC_SIM_PATH': '/fake/isaac/sim/path',
        'NUCLEUS_PATH': '/fake/nucleus/path',
        'PYTHONPATH': '/fake/python/path',
    }
    
    original_vars = {}
    for key, value in test_vars.items():
        original_vars[key] = os.environ.get(key)
        os.environ[key] = value
    
    yield
    
    # Restore original environment
    for key, original_value in original_vars.items():
        if original_value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = original_value


@pytest.fixture
def mock_usd_stage():
    """Mock USD stage for testing."""
    mock_stage = MagicMock()
    mock_stage.GetRootLayer.return_value = MagicMock()
    mock_stage.GetPrimAtPath.return_value = MagicMock()
    
    with patch('pxr.Usd.Stage.Open', return_value=mock_stage):
        yield mock_stage


@pytest.fixture(scope="session")
def test_data_dir() -> Path:
    """Path to test data directory."""
    return Path(__file__).parent / "data"


@pytest.fixture
def capture_logs(caplog):
    """Fixture to capture and provide log records."""
    caplog.set_level("DEBUG")
    return caplog


# Markers for different test types
pytest.mark.unit = pytest.mark.unit
pytest.mark.integration = pytest.mark.integration
pytest.mark.slow = pytest.mark.slow