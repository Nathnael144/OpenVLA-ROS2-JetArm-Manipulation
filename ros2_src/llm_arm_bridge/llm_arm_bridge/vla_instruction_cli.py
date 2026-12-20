#!/usr/bin/env python3
import sys

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger


HELP = """
Instruction CLI
---------------
Type natural-language instructions and press Enter to publish them to /vla/instruction.

Commands:
  :start    start a new recording episode
  :success  stop current episode and mark it successful
  :fail     stop current episode and mark it failed
  :help     print help
  :quit     exit
"""


class VlaInstructionCli(Node):
    def __init__(self):
        super().__init__('vla_instruction_cli')
        self.pub = self.create_publisher(String, '/vla/instruction', 10)
        self.start_client = self.create_client(Trigger, '/vla_data_recorder/start_episode')
        self.stop_client = self.create_client(SetBool, '/vla_data_recorder/stop_episode')

    def wait_for_services(self):
        self.get_logger().info('Waiting for recorder services...')
        self.start_client.wait_for_service()
        self.stop_client.wait_for_service()

    def publish_instruction(self, text):
        msg = String()
        msg.data = text
        self.pub.publish(msg)
        self.get_logger().info(f'Published instruction: {text}')

    def start_episode(self):
        future = self.start_client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self, future)
        result = future.result()
        self.get_logger().info(f'start_episode: success={result.success} message={result.message}')

    def stop_episode(self, success):
        req = SetBool.Request()
        req.data = success
        future = self.stop_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        result = future.result()
        self.get_logger().info(f'stop_episode: success={result.success} message={result.message}')


def main(args=None):
    rclpy.init(args=args)
    node = VlaInstructionCli()
    node.wait_for_services()
    print(HELP)
    try:
        while rclpy.ok():
            line = input('vla> ').strip()
            if not line:
                continue
            if line == ':quit':
                break
            if line == ':help':
                print(HELP)
                continue
            if line == ':start':
                node.start_episode()
                continue
            if line == ':success':
                node.stop_episode(True)
                continue
            if line == ':fail':
                node.stop_episode(False)
                continue
            node.publish_instruction(line)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
