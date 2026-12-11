penelopeia_net_test 127.0.0.1 9000 2.5：连上桥接，按住 W 和 Shift 2.5 秒，再请退。
net_test.out        15:11，桥接是脚本模式：ACK 的 forward 仍是 +0.20（客户端的按键没有被用上）。
net_test_2.out      15:15，同上，再确认一次。
net_test_client.out 15:26，桥接是客户端模式：bridge_client.log 里这次连接期间的 ACK 是
                    chunk=20 forward=+0.76（按住的头一块，只盖住一部分）、chunk=21 forward=+1.00（整块按住）、
                    chunk=22 forward=+0.54（松开的那一块）。
