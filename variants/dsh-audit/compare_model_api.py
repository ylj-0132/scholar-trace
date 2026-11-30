"""Replay one LightMem Locator directly against the same offline model fixture."""
import json
from urllib.request import Request, urlopen

from offline import main as run_audit, model, response


def request_tool_call(url, body):
    request = Request(f'{url}/messages', data=json.dumps(body).encode('utf8'),
                      headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=5) as stream:
        events = [json.loads(line[6:]) for line in stream if line.startswith(b'data: ')]
    (started,) = [item['content_block'] for item in events if item['type'] == 'content_block_start']
    assert started['type'] == 'tool_use' and started['name'] == 'structured_output'
    arguments = ''.join(item['delta']['partial_json'] for item in events
                        if item['type'] == 'content_block_delta')
    return {**started, 'input': json.loads(arguments)}


def main():
    locator_requests = []

    def capture(body):
        user = next(m for m in body['messages'] if m['role'] == 'user')
        first = next(block['text'] for block in user['content'] if block['type'] == 'text')
        if first.startswith('{'):
            task = json.loads(first)
            if task.get('role') == 'locator' and task.get('question') == 'What does Table 6 measure?':
                locator_requests.append(body)
        return response(body)

    run = run_audit(interruption=False, respond=capture)
    initial, retried = locator_requests
    assert [tool['name'] for tool in initial['tools']] == ['structured_output']
    error_result = next(block for message in retried['messages'] for block in message['content']
                        if block['type'] == 'tool_result')
    assert error_result['is_error'] and error_result['tool_use_id'] == 'invalid-pages'

    with model() as (url, direct_requests, failures):
        rejected = request_tool_call(url, initial)
        assert rejected['input'] == {'pages': ['9']}
        direct_retry = {**initial, 'messages': [*initial['messages'],
            {'role': 'assistant', 'content': [rejected]},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': rejected['id'],
              'is_error': True, 'content': [{'type': 'text', 'text': 'pages must contain integers'}]}]},
        ]}
        accepted = request_tool_call(url, direct_retry)
        assert accepted['input'] == {'pages': [9]} and not failures

    snapshot = json.loads((run / 'result.json').read_text('utf8'))
    finding = next(item for item in snapshot['findings'] if item['id'] == 'r2-t1-f1')
    assert finding['pages'] == accepted['input']['pages']
    assert len(direct_requests) == len(locator_requests) == 2
    session_path = snapshot['sessions'][finding['locator_session_id']]
    session_lines = (run / session_path).read_text('utf8').splitlines()
    header = json.loads(session_lines[0])
    assert header['parentSession'] == snapshot['root_session_id']
    results = [event for event in map(json.loads, session_lines[1:]) if event['type'] == 'tool/result']
    assert [(event['data']['message']['toolCallId'], event['data']['message']['isError']) for event in results] == [
        ('invalid-pages', True), ('submit-pages', False),
    ]
    target = run / 'model-api-comparison.json'
    target.write_text(json.dumps({
        'question': 'What does Table 6 measure?', 'paper_sha256': snapshot['paper_sha256'],
        'same_initial_request': True, 'pages': finding['pages'],
        'direct': {'requests': len(direct_requests), 'invalid_arguments': rejected['input'],
                   'validation_error_sender': 'caller'},
        'dsh': {'requests': len(locator_requests), 'validation_error_sender': 'dsh',
                'session_path': session_path, 'parent_session_id': header['parentSession'],
                'tool_results': [{'seq': event['seq'], 'source_seqs': event['sourceEventSeqs'],
                                  'is_error': event['data']['message']['isError']} for event in results]},
        'measurement': 'offline protocol replay with synthetic token usage',
    }, indent=2), encoding='utf8')
    print(f'Model API comparison verified: {target}')


if __name__ == '__main__':
    main()
