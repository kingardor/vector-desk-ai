# Vector Desk AI
#
#   tilt up              robot mode (WirePod must be running)
#   tilt up -- --sim     no robot: simulated Vector, same brain, ears and voice
#   tilt down            stops what Tilt started (never touches your browser)

config.define_bool('sim')
cfg = config.parse()
SIM = cfg.get('sim', False)

local_resource(
    'deps',
    cmd='uv venv --python 3.11 --allow-existing && uv pip install -r requirements.txt',
    deps=['requirements.txt'],
    labels=['local'],
)

local_resource(
    'ollama',
    serve_cmd='bash scripts/ollama_serve.sh',
    readiness_probe=probe(http_get=http_get_action(port=11434, path='/'), period_secs=3, failure_threshold=15),
    labels=['local'],
)

app_deps = ['deps', 'ollama']
if not SIM:
    local_resource(
        'wirepod-check',
        cmd='nc -z localhost 443 && echo "WirePod listening on :443" || (echo "WirePod not running: open WirePod first, or use tilt up -- --sim" && exit 1)',
        labels=['local'],
    )
    app_deps.append('wirepod-check')

local_resource(
    'vector-app',
    serve_cmd='.venv/bin/python app.py' + (' --sim' if SIM else ''),
    deps=['app.py', 'src/', 'prompts/', 'web/'],
    readiness_probe=probe(http_get=http_get_action(port=8000, path='/api/state'), period_secs=3, failure_threshold=40),
    resource_deps=app_deps,
    links=[link('http://127.0.0.1:8000', 'Vector')],
    labels=['app'],
)
