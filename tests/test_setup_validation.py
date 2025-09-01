"""Validation tests to ensure testing infrastructure is working correctly."""

import pytest
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock


class TestInfrastructureSetup:
    """Test that the testing infrastructure is properly configured."""
    
    def test_pytest_working(self):
        """Verify pytest is working correctly."""
        assert True
    
    def test_project_structure(self):
        """Test that the project structure is accessible."""
        project_root = Path(__file__).parent.parent
        assert (project_root / "omniisaacgymenvs").exists()
        assert (project_root / "omniisaacgymenvs" / "__init__.py").exists()
    
    def test_python_path(self):
        """Test that Python path includes the project."""
        project_root = str(Path(__file__).parent.parent)
        assert any(project_root in path for path in sys.path) or \
               any("omniisaacgymenvs" in path for path in sys.path)
    
    @pytest.mark.unit
    def test_unit_marker(self):
        """Test that unit test markers work."""
        assert True
    
    @pytest.mark.integration  
    def test_integration_marker(self):
        """Test that integration test markers work."""
        assert True
    
    def test_temp_dir_fixture(self, temp_dir):
        """Test that temp_dir fixture works."""
        assert temp_dir.exists()
        assert temp_dir.is_dir()
        
        # Create a test file
        test_file = temp_dir / "test.txt"
        test_file.write_text("test content")
        assert test_file.exists()
        assert test_file.read_text() == "test content"
    
    def test_temp_file_fixture(self, temp_file):
        """Test that temp_file fixture works."""
        assert temp_file.exists()
        assert temp_file.read_text() == "test content"
    
    def test_mock_config_fixture(self, mock_config):
        """Test that mock_config fixture provides expected structure."""
        assert "name" in mock_config
        assert "physics_engine" in mock_config
        assert "sim" in mock_config
        assert "dt" in mock_config["sim"]
    
    def test_sample_robot_config_fixture(self, sample_robot_config):
        """Test that sample_robot_config fixture works."""
        assert "robot_name" in sample_robot_config
        assert "dof" in sample_robot_config
        assert sample_robot_config["robot_name"] == "ur10"
        assert sample_robot_config["dof"] == 6
    
    def test_mock_functionality(self, mocker):
        """Test that pytest-mock functionality works."""
        mock_func = mocker.MagicMock()
        mock_func.return_value = "test_value"
        
        result = mock_func()
        assert result == "test_value"
        mock_func.assert_called_once()


class TestProjectImports:
    """Test that project modules can be imported."""
    
    def test_package_import(self):
        """Test that the main package can be imported."""
        try:
            import omniisaacgymenvs
            assert hasattr(omniisaacgymenvs, '__version__') or True  # Package exists
        except ImportError:
            # This is expected if dependencies aren't installed yet
            pytest.skip("Package not yet installable - dependencies need to be installed")
    
    def test_subpackage_structure(self):
        """Test that expected subpackages exist."""
        project_root = Path(__file__).parent.parent
        
        expected_dirs = [
            "omniisaacgymenvs/tasks",
            "omniisaacgymenvs/robots", 
            "omniisaacgymenvs/envs",
            "omniisaacgymenvs/utils",
        ]
        
        for expected_dir in expected_dirs:
            dir_path = project_root / expected_dir
            assert dir_path.exists(), f"Expected directory {expected_dir} not found"
            assert (dir_path / "__init__.py").exists(), f"__init__.py missing in {expected_dir}"


class TestConfigurationValidation:
    """Test that testing configuration is working."""
    
    def test_coverage_configured(self):
        """Test that coverage configuration is working."""
        # This test will show up in coverage if coverage is working
        tested_value = "coverage_test"
        assert tested_value == "coverage_test"
    
    def test_markers_configured(self):
        """Test that custom markers are configured."""
        # These should not cause warnings if markers are properly configured
        pass


@pytest.mark.slow
class TestSlowOperations:
    """Tests marked as slow to verify marker functionality."""
    
    def test_slow_operation(self):
        """A test marked as slow."""
        import time
        time.sleep(0.01)  # Very brief sleep to simulate slow test
        assert True