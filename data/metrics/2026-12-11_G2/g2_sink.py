import socket, time
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", 9000)); s.listen(1)
print("ready", flush=True)
c, _ = s.accept()
t = time.monotonic(); c.sendall(bytes(20 << 20)); c.close()
print("sent 20 MB in %.2f s" % (time.monotonic() - t), flush=True)
