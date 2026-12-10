"""Print the physical host name of an enflame CI job container.

The container hostname is random and runner pods are replaced often, so
neither identifies the machine behind a model store. The job container gets
the host docker socket bind-mounted; a read-only GET /info returns the
daemon's name, which is the host's hostname. Standard library only.
"""
import http.client
import json
import socket

SOCKET = "/var/run/docker.sock"


class UnixConnection(http.client.HTTPConnection):
    def __init__(self):
        super().__init__("localhost", timeout=10)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(SOCKET)


def main():
    conn = UnixConnection()
    conn.request("GET", "/info")
    info = json.loads(conn.getresponse().read())
    print("host: {}".format(info.get("Name")))


if __name__ == "__main__":
    main()
