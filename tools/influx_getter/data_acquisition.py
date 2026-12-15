import influxdb_client
import sys

from .secrets_finder import find_secrets_json, secrets_priority

class AcquiredData:
    def __init__(self, time, entity, value, unit):
        self.time = time
        self.entity = entity
        self.value = value
        self.unit = unit


class InfluxAcquire:
    def __init__(self, url, bucket, org, verbose = True, interactive = False):
        self.url = url
        self.bucket = bucket
        self.org = org
        self.verbose = verbose
        self.interactive = interactive
        priorities = secrets_priority([1])
        secrets = find_secrets_json(priorities, self.verbose, self.interactive)
        self.token = secrets["Influx_Token"]
        self.user = secrets["Influx_Username"]
        self.password = secrets["Influx_Password"]
        self.client = influxdb_client.InfluxDBClient(
            url=self.url,
            token=self.token,
            org=org
            )

    def acquire_data(self, time_in_minutes=10):
        query_api = self.client.query_api()

        QUERY = f'from(bucket:"{self.bucket}") \
            |> range(start: -{time_in_minutes}m) \
            |> filter(fn:(r) => r._field == "value")'

        data_acquired = query_api.query(query=QUERY, org=self.org)

        data = []

        for table in data_acquired:
            for record in table.records:
                data.append(AcquiredData(record.get_time(), record.values["entity_id"], record.get_value(), record.get_measurement()))

        return data

    def ping(self):
        import subprocess
        try:
            cmd = ["ping", "-n", "1", self.url] if subprocess.os.name == "nt" else ["ping", "-c", "1", self.host]
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

            output = result.stdout.lower()
            if result.returncode == 1 or "unreachable" in output:
                return False
            return True
            
        except Exception as e:
            print(f"Exception while trying to ping {self.url}: {e}")
            sys.exit(1)