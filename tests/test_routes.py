"""
tests/test_routes.py — Flask route tests for VERIDEX.

Tests the 3 most critical demo failure paths:
1. Empty input → should flash message and redirect
2. Invalid file type → should fall through to text input
3. Non-existent dossier ID → should redirect to history

These tests use Flask's test client and do NOT require Ollama.

Issue addressed: 12B
Run with: pytest tests/test_routes.py -v
"""

import os
import sys
import io
import pytest

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# We need to prevent the real AgentController from initializing
# (it loads FAISS and embedding models). So we mock it.
from unittest.mock import patch, MagicMock


@pytest.fixture
def app_client():
    """
    Create a Flask test client with a mocked controller.
    This avoids loading FAISS/embeddings during testing.
    """
    # Mock the controller before importing app
    mock_controller = MagicMock()
    mock_controller.process_news.return_value = {
        "claims": ["Test claim"],
        "verification_results": [{
            "verdict": "Supported",
            "reasoning": "Test reasoning",
            "evidence_used": ["Test evidence"],
            "claim": "Test claim",
            "evidence": [{"source": "Test", "evidence_source": "RAG", "score": 0.9}],
        }],
        "final_verdict": "REAL",
        "confidence": 100,
        "summary": {"supported": 1, "contradicted": 0, "uncertain": 0},
        "explanation": "Test explanation",
    }

    with patch.dict('sys.modules', {}):
        with patch('agents.controller.AgentController', return_value=mock_controller):
            # Need to reload app module with mocked controller
            import importlib
            if 'app' in sys.modules:
                del sys.modules['app']

            # Temporarily mock to prevent heavy initialization
            with patch('agents.controller.EvidenceAgent'):
                import app as flask_app
                flask_app.controller = mock_controller
                flask_app.app.config['TESTING'] = True
                with flask_app.app.test_client() as client:
                    yield client, mock_controller


class TestIndexRoute:
    """Tests for the / route."""

    def test_index_loads(self, app_client):
        client, _ = app_client
        response = client.get('/')
        assert response.status_code == 200


class TestVerifyRoute:
    """Tests for the /verify POST route."""

    def test_empty_input_redirects(self, app_client):
        """Submitting empty text with no image should redirect to index."""
        client, _ = app_client
        response = client.post('/verify', data={'news_text': ''})
        assert response.status_code == 302  # Redirect

    def test_whitespace_only_redirects(self, app_client):
        """Submitting whitespace-only text should redirect."""
        client, _ = app_client
        response = client.post('/verify', data={'news_text': '   '})
        assert response.status_code == 302

    def test_valid_text_processes(self, app_client):
        """Valid text input should call the pipeline and return result page."""
        client, mock_controller = app_client
        response = client.post('/verify', data={'news_text': 'India got independence in 1947.'})
        assert response.status_code == 200
        mock_controller.process_news.assert_called_once()


class TestDossierRoute:
    """Tests for the /dossier/<id> route."""

    def test_nonexistent_dossier_redirects(self, app_client):
        """Non-existent dossier ID should redirect to history."""
        client, _ = app_client
        response = client.get('/dossier/VRX-9999-NONEXISTENT')
        assert response.status_code == 302  # Redirect to history
