#!/usr/bin/env python3
# Camera viewer — mirrors camera_topic_invoke from example package
import os
os.environ.setdefault('DISPLAY', ':0')

import cv2
import rclpy
import queue
import threading
import signal
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class CameraViewer(Node):
    def __init__(self):
        super().__init__('camera_viewer')
        self.running = True
        self.bridge = CvBridge()
        self.image_queue = queue.Queue(maxsize=2)

        signal.signal(signal.SIGINT, self._shutdown)

        self.create_subscription(Image, '/depth_cam/rgb/image_raw',
                                 self._image_cb, 1)
        self.get_logger().info('Camera viewer ready — waiting for frames...')

        # imshow runs in background thread (same as camera_topic_invoke)
        threading.Thread(target=self._display_loop, daemon=True).start()

    def _image_cb(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            if self.image_queue.full():
                self.image_queue.get_nowait()
            self.image_queue.put(frame)
        except Exception as e:
            self.get_logger().error(f'Image convert error: {e}')

    def _display_loop(self):
        while self.running:
            frame = self.image_queue.get()
            if self.running and frame is not None:
                cv2.imshow('JetArm Camera', frame)
                cv2.waitKey(1)

    def _shutdown(self, signum, frame):
        self.running = False
        cv2.destroyAllWindows()
        rclpy.shutdown()


def main():
    rclpy.init()
    node = CameraViewer()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
