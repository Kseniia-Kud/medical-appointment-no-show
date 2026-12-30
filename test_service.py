"""Send two example requests to a running service and check the answers.

Usage:  python test_service.py [base_url]      (default: http://localhost:9696)
"""
import json
import sys
from urllib.request import Request, urlopen

base_url = sys.argv[1] if len(sys.argv) > 1 else 'http://localhost:9696'

# Same patient, booked on the same day vs. three weeks ahead
same_day = {
    'gender': 'F', 'scheduled_day': '2016-05-10T08:00:00Z', 'appointment_day': '2016-05-10',
    'age': 34, 'neighbourhood': 'JARDIM CAMBURI', 'scholarship': 0, 'hipertension': 0,
    'diabetes': 0, 'alcoholism': 0, 'handcap': 0, 'sms_received': 0,
}
three_weeks = dict(same_day, scheduled_day='2016-04-19T08:00:00Z', sms_received=1)


def predict(payload):
    request = Request(f'{base_url}/predict', data=json.dumps(payload).encode('utf-8'),
                      headers={'Content-Type': 'application/json'}, method='POST')
    with urlopen(request) as response:
        return json.load(response)


for name, payload in [('booked the same day', same_day), ('booked 3 weeks ahead', three_weeks)]:
    result = predict(payload)
    assert set(result) == {'no_show_probability', 'will_miss', 'threshold'}
    assert 0 <= result['no_show_probability'] <= 1
    print(f'{name}: {result}')

assert predict(three_weeks)['no_show_probability'] > predict(same_day)['no_show_probability'], \
    'a long wait should increase the no-show probability'
print('OK')
