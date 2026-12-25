"""Tests for the read-only Flask endpoints (/, /api/examples, /api/health).

Run from the repo root:  python -m pytest tests -q
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app', 'backend'))
from app import app  # noqa: E402


@pytest.fixture
def client():
    return app.test_client()


def test_index_serves_frontend(client):
    r = client.get('/')
    assert r.status_code == 200
    assert b'<html' in r.data.lower()


def test_examples_shape(client):
    body = client.get('/api/examples').get_json()
    assert body['success'] is True
    assert body['examples']
    for ex in body['examples']:
        assert isinstance(ex['text'], str) and ex['text'].strip()
        assert ex['category'] in {'Positive', 'Negative', 'Neutral', 'Mixed'}


def test_examples_are_analyzable(client):
    """Every demo sentence offered to the UI must be accepted by /api/analyze."""
    for ex in client.get('/api/examples').get_json()['examples']:
        r = client.post('/api/analyze', json={'text': ex['text']})
        assert r.status_code == 200, ex['text']
        assert r.get_json()['success'] is True


def test_health_payload(client):
    body = client.get('/api/health').get_json()
    assert body['success'] is True
    assert body['status'] == 'healthy'
    assert body['model']


@pytest.mark.parametrize('path', ['/api/analyze'])
def test_analyze_rejects_get(client, path):
    assert client.get(path).status_code == 405
