"""One evaluation episode: observe, ask the model, run the first tool call it emits, repeat.

The model sees table-aligned coordinates (sft_frame) while the tools act in the robot base frame. Every response is
parsed leniently (the first tool call wins, trailing output is ignored) and the strict verdict is kept in
parser_audit.json.
"""
import json
import re
import time
from pathlib import Path

from deform_guava.agent.engine import sft_frame
from deform_guava.agent.engine.rollout_env import _save_png, _to_data_url
from deform_guava.agent.engine.terminal_prose import terminal_with_prose
from deform_guava.agent.engine.trajectory import _fmt_tool_result
from deform_guava.agent.engine.xml_tool_parser import parse
from deform_guava.agent.tools.coordinate_frame import model_registry
from deform_guava.agent.tools.schema import tools_to_prompt
from deform_guava.agent.tools.tools import _gripper_state_text, _refresh

MAX_TOKENS = 8192


def write(path: Path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def json_value(raw):
    if isinstance(raw, str):
        try:
            decoded = json.loads(raw)
            if isinstance(decoded, (dict, list)):
                return decoded
        except ValueError:
            pass
    return raw


REASONING_TAGS = ("think", "plan")


def strict_decision(content):
    """One optional leading reasoning block, then exactly one tool call or a terminal declaration."""
    answer = content.strip()
    closes = [tag for tag in REASONING_TAGS if f'</{tag}>' in answer]
    if closes:
        tag = min(closes, key=lambda t: answer.index(f'</{t}>'))
        prefix, answer = answer.split(f'</{tag}>', 1)
        if f'<{tag}>' in prefix and (not prefix.startswith(f'<{tag}>') or prefix.count(f'<{tag}>') != 1):
            raise ValueError('Malformed leading reasoning block')
        answer = answer.strip()
    if any(f'<{tag}>' in answer or f'</{tag}>' in answer for tag in REASONING_TAGS):
        raise ValueError('Multiple or unclosed reasoning blocks')
    terminal = terminal_with_prose(answer)
    if terminal:
        return 'terminal', terminal
    match = re.fullmatch(r'<tool_call>(.*?)</tool_call>', answer, re.S)
    if match and answer.count('<tool_call>') == 1 and answer.count('</tool_call>') == 1:
        body = match[1].strip()
        if body.startswith('{'):
            value = json.loads(body)
            if (not isinstance(value, dict) or set(value) != {'name', 'arguments'}
                    or not isinstance(value['name'], str) or not value['name'].strip()
                    or not isinstance(value['arguments'], dict)):
                raise ValueError('Invalid tool-call schema')
        else:
            value = parse(answer)['tool_call']
        if value and isinstance(value['arguments'], dict):
            return 'tool', value
    raise ValueError('Expected one mode-compatible action or a terminal declaration')


def _json_object(s):
    try:
        obj, _ = json.JSONDecoder().raw_decode(s.strip())
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


def first_tool_call(text):
    """The first tool call in any of the formats models emit: <tool_call>{...}</tool_call>, {"name", "arguments"},
    <function=name {...}> or {"tool", "args"}."""
    m = re.search(r'<tool_call>(.*?)</tool_call>', text, re.S)
    if m:
        obj = _json_object(m.group(1))
        if obj and isinstance(obj.get('arguments'), dict):
            return obj['name'], obj['arguments']
    for m in re.finditer(r'"name"\s*:\s*"(\w+)"', text):
        start = text.rfind('{', 0, m.start())
        if start >= 0:
            obj = _json_object(text[start:])
            if obj and isinstance(obj.get('arguments'), dict):
                return obj['name'], obj['arguments']
    m = re.search(r'<function=(\w+)\s*(\{)', text)
    if m:
        obj = _json_object(text[m.start(2):])
        if obj:
            return m.group(1), obj
    for m in re.finditer(r'"tool"\s*:\s*"(\w+)"', text):
        start = text.rfind('{', 0, m.start())
        if start >= 0:
            obj = _json_object(text[start:])
            if obj and isinstance(obj.get('args'), dict):
                return obj['tool'], obj['args']
    return None, {}


def decision(content, audit):
    record = {'response_index': len(audit), 'raw_content': content}
    try:
        strict_decision(content)
        record['strict_valid'] = True
    except ValueError as exc:
        record.update(strict_valid=False, strict_error=str(exc))
    name, args = first_tool_call(content)
    match = re.search(r'<tool_call>(.*?)</tool_call>', content, re.S)
    record['tool_call_count'] = content.count('<tool_call>')
    if match:
        record['ignored_after_first_call'] = content[match.end():]
        try:
            body = match[1].strip()
            _, end = json.JSONDecoder().raw_decode(body)
            record['ignored_json_suffix'] = body[end:]
        except ValueError:
            record['json_prefix_decoded'] = False
    record['selected'] = {'name': name, 'arguments': args} if name else None
    audit.append(record)
    if name:
        return 'tool', {'name': name, 'arguments': args}
    return strict_decision(content)


def observation(image_url, gripper, result='', initial=False, task_name='', tool_text=''):
    text = f'Task: {task_name}\n\nAvailable tools:\n{tool_text}\n\n{gripper}' if initial else f'{result}\n{gripper}'
    return [{'type': 'image_url', 'image_url': {'url': image_url}}, {'type': 'text', 'text': text}]


def state(engine):
    score = engine.env.rob.score()
    return {'held': None, 'objects': {}, 'success': score['success'], 'scorer_audit': score,
            'gripper': _gripper_state_text(engine.ctx)}


def run_episode(engine, client, index, root, seed):
    folder = root / 'full' / f'episode_{index:03d}'
    folder.mkdir(parents=True, exist_ok=False)
    audit = []
    try:
        return _run(engine, client, index, folder, seed, audit)
    finally:
        write(folder / 'parser_audit.json', audit)


def _run(engine, client, index, folder, seed, audit):
    engine.episode(index, folder).reset(seed=seed)
    tool_text = tools_to_prompt(model_registry(engine.ctx, engine.registry))
    from deform_guava.sim.video import record_episode
    with record_episode(engine.env, folder / 'episode.mp4', engine.record_video, engine.video_fps):
        offset = sft_frame.measured_offset(engine.env)
        write(folder / 'coordinate_calibration.json', {'model_z_equals_base_z_plus': offset,
              'audit_states_frame': 'original robot base; object positions explicitly world'})
        registry = engine.registry
        actions, responses, audit_messages = [], [], []
        messages = [{'role': 'system', 'content': engine.system_prompt}]
        terminal = None
        started = time.time()

        def observe(result='', initial=False):
            _refresh(engine.ctx)
            image_path = folder / f'observation_{len(responses):03d}.png'
            _save_png(engine.ctx.last_rgb, image_path)
            gripper = sft_frame.gripper_text(engine.ctx, _gripper_state_text(engine.ctx), offset)
            parts = observation(_to_data_url(engine.ctx.last_rgb), gripper, result, initial,
                                engine.cfg.task_name, tool_text)
            message = {'role': 'user' if initial else 'tool', 'content': parts}
            messages.append(message)
            audit_messages.append({'role': message['role'], 'content': [
                {'type': 'image_url', 'image_url': {'url': str(image_path.resolve())}}, parts[1]]})

        initial_state = state(engine)
        observe(initial=True)

        def invoke(name, **kwargs):
            if len(actions) >= engine.max_actions:
                raise RuntimeError('Tool-call budget exhausted')
            if name not in registry:
                raise ValueError(f'Unknown tool: {name}')
            entry = {'index': len(actions), 'name': name, 'args': (), 'kwargs': kwargs, 'before': state(engine),
                     'sim_start': engine.env.sim_time}
            actions.append(entry)
            try:
                physical_kwargs = sft_frame.physical_arguments(name, kwargs, offset)
                entry['physical_kwargs'] = physical_kwargs
                raw = registry[name](**physical_kwargs)
                entry['physical_result'] = json_value(raw)
                raw = sft_frame.model_result(name, raw, offset)
                entry.update(ok=True, result=json_value(raw))
                return json_value(raw)
            except Exception as exc:
                entry.update(ok=False, error=str(exc))
                raise
            finally:
                _refresh(engine.ctx)
                entry['sim_end'] = engine.env.sim_time
                entry['after'] = state(engine)
                img = folder / f"action_{entry['index']:03d}_{name}.png"
                _save_png(engine.ctx.last_rgb, img)
                entry['image'] = str(img.resolve())
                write(folder / 'actions.json', actions)

        end_reason = 'action_limit'
        try:
            while len(actions) < engine.max_actions and len(responses) < engine.max_decisions:
                response = client.chat.completions.create(model=engine.model_name, messages=messages,
                                                           temperature=0, max_tokens=MAX_TOKENS)
                text = response.choices[0].message.content or ''
                responses.append({'content': text, 'finish_reason': response.choices[0].finish_reason,
                                  'usage': response.usage.model_dump() if response.usage else None})
                if getattr(response, 'response_audit', None) is not None:
                    responses[-1]['response_audit'] = response.response_audit
                write(folder / 'responses.json', responses)
                if response.choices[0].finish_reason == 'length':
                    end_reason = 'incomplete_model_output'
                    break
                try:
                    kind, value = decision(text, audit)
                except ValueError:
                    end_reason = 'invalid_model_output'
                    break
                message = {'role': 'assistant', 'content': text}
                messages.append(message)
                audit_messages.append(message)
                if kind == 'terminal':
                    terminal = value
                    end_reason = 'model_terminal'
                    break
                try:
                    raw = invoke(value['name'], **value['arguments'])
                    feedback_args = dict(value['arguments'])
                    if value['name'] in ('get_position', 'get_position_and_size'):
                        feedback_args['object_name'] = feedback_args.get('target_name', feedback_args.get('object_name', 'object'))
                    feedback = _fmt_tool_result(value['name'], feedback_args,
                                                json.dumps(raw) if isinstance(raw, (dict, list)) else str(raw))
                except Exception as exc:
                    feedback = f"Error calling {value['name']}: {exc}"
                observe(feedback)
                write(folder / 'messages.json', [{'role': 'system', 'content': engine.system_prompt}] + audit_messages)
        except Exception as exc:
            end_reason = 'infrastructure_error'
            write(folder / 'error.json', {'type': type(exc).__name__, 'error': str(exc)})
        final = state(engine)
        _refresh(engine.ctx)
        _save_png(engine.ctx.last_rgb, folder / 'final.png')
        write(folder / 'messages.json', [{'role': 'system', 'content': engine.system_prompt}] + audit_messages)
        result = {'task': engine.cfg.sim.task, 'mode': 'full', 'episode': index, 'seed_label': seed,
                  'initial': initial_state, 'final': final, 'success': final['success'],
                  'success_at_stop': final['success'], 'stable_final_audits': [],
                  'ever_success': initial_state['success'] or any(a['after']['success'] for a in actions),
                  'end_reason': end_reason, 'terminal': terminal, 'actions': len(actions),
                  'decisions': len(responses), 'seconds': time.time() - started}
        write(folder / 'result.json', result)
        print(json.dumps({k: v for k, v in result.items() if k not in ('initial', 'final')}), flush=True)
        return result
