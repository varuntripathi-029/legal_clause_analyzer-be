def test_main_module_imports():
    """Catches syntax and wiring errors in main.py, which the unit tests don't otherwise load."""
    import main

    paths = {route.path for route in main.app.routes}
    assert {"/api/analyze/text", "/api/upload", "/api/chat"} <= paths
