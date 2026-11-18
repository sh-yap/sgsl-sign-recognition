"""Shared teaching instruction helpers for landmark feedback."""
import re

from demo.comparison import component_key, instruction


def identity(finding):
    return component_key(finding) + '.' + finding.get('expected_state', '')


def educator_instruction(finding):
    text = str(finding.get('instruction', '')).strip()
    words = set(re.findall(r'[a-z]+', text.lower()))
    permitted = {finding.get('finger'), finding.get('related_finger')}
    if 'pinky' in permitted:
        permitted.add('little')
    named = words & {'thumb', 'index', 'middle', 'ring', 'pinky', 'little'}
    state = finding['expected_state']
    actions = {'curled': ('curl', 'bend', 'fold'), 'extended': ('extend', 'straighten'),
        'together': ('closer', 'together'), 'spread': ('apart', 'spread'),
        'higher': ('higher', 'raise'), 'lower': ('lower',), 'larger': ('wider', 'larger'),
        'smaller': ('smaller',), 'touching': ('closer',), 'separated': ('away', 'farther'),
        'up': ('up', 'upward', 'upwards'), 'down': ('down', 'downward', 'downwards')}
    opposite = {'curled': {'extend', 'straighten'}, 'extended': {'curl', 'fold'},
        'higher': {'lower'}, 'lower': {'higher', 'raise'}, 'larger': {'smaller'}, 'smaller': {'larger'}}
    forbidden = ('reference', 'landmark', 'prompt', 'touch', 'press', 'tightly', 'rotation', 'depth', 'confidence')
    valid = (0 < len(text) <= 240 and named <= permitted and finding['hand'] in words
             and not any(w in text.lower() for w in forbidden)
             and not (words & opposite.get(state, set()))
             and state in actions and bool(words & set(actions[state])))
    return text if valid else instruction(finding)
