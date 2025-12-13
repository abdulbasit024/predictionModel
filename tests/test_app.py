import pytest

def test_home(client):
    response = client.get('/')
    assert response.status_code == 200
    # Check for some HTML content
    assert b"<!DOCTYPE html>" in response.data or b"<html" in response.data.lower()

def test_predict_success(client):
    data = {
        'ID': 295,
        'Gender': 0,
        'Study_Hours': 18,
        'Attendance': 66.6,
        'Past_Exam_Scores': 64,
        'Internet_Access_at_Home': 0,
        'Extracurricular_Activities': 0,
        'Final_Exam_Score': 50
    }
    response = client.post('/predict', json=data)
    assert response.status_code == 200
    json_data = response.get_json()
    assert "message" in json_data
    assert json_data["message"] in ["Congrats! You are Pass", "Sorry! You are Fail"]

def test_predict_bad_request(client):
    # Missing required fields
    data = {
        'ID': 123
    }
    # In testing mode, Flask usually propagates exceptions.
    # We expect a KeyError because the code doesn't handle validation.
    with pytest.raises(KeyError):
        client.post('/predict', json=data)
