import influxdb_client
import sys

from .secrets_finder import find_secrets_json, secrets_priority

class AcquiredData:
    def __init__(self, time, topic, field, value):
        self.time = time
        self.topic = topic
        self.field = field
        self.value = value
        self.name = self.get_friendly_name()

    def get_friendly_name(self):
        return f"{self.topic.split("/")[-1]}/{self.field}"

    def get_info(self):
        return f"Value for {self.name} recorded at {self.time}: {self.value}"

    def is_metadata(self):
        METADATA_LABELS = ["battery", "linkquality", "device_temperature", "detection_interval", "power_outage_count",
                           "sensitivity", "voltage"]
        for label in METADATA_LABELS:
            if label in self.field:
                return True
        return False


class InfluxAcquire:
    def __init__(self, url : str, org : str, bucket : str, verbose = True, interactive = False):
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

    def acquire_data(self, time_in_minutes=10, recover_attempt = False) -> list[AcquiredData]:
        query_api = self.client.query_api()

        QUERY = f'from(bucket:"{self.bucket}") \
            |> range(start: -{time_in_minutes}m)'

        try:
            data_acquired = query_api.query(query=QUERY, org=self.org)
        except Exception as e:
            if recover_attempt:
                raise Exception("Couldn't connect to the database.\n ", e)
            print("Exception happened: ", e)
            print("Trying to recover")
            attempts = 10
            for a in range(attempts):
                if self.ping():
                    return self.acquire_data(time_in_minutes, True)
            raise Exception("Couldn't connect to the database.\n ", e)

        data = []

        for table in data_acquired:
            for record in table.records:
                data.append(AcquiredData(record.get_time(), record.values["topic"], record.values["_field"], record.get_value()))

        return data

    def ping(self):
        import subprocess
        url = self.url.split(":")[-2].split("/")[-1] # aligned for url http://IP_ADDRESS:PORT/
        try:
            cmd = ["ping", "-n", "1", url] if subprocess.os.name == "nt" else ["ping", "-c", "1", url]
            if self.verbose:
                print(f"[PING] Checking connection, running {cmd}")
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

            output = result.stdout.lower()
            if result.returncode != 0 or "unreachable" in output:
                return False
            return True
            
        except Exception as e:
            print(f"Exception while trying to ping {self.url}: {e}")
            sys.exit(1)