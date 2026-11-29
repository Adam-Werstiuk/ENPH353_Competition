"""Test DirtFollower. Run from the src/my_controller folder.

  Saved images (no simulator needed):
      python3 -m my_controller.dirt_test photo1.png photo2.png

  Live camera, wheels OFF (only shows what it would do):
      python3 -m my_controller.dirt_test --live

  Live camera, wheels ON:
      python3 -m my_controller.dirt_test --live --drive

  In the live window press s to save the raw frame, q to quit.
"""
import argparse
import os

import cv2

from .dirt_follower import DirtFollower


def test_images(paths):
    os.makedirs('dirt_debug', exist_ok=True)
    for i, path in enumerate(paths):
        frame = cv2.imread(path)
        if frame is None:
            print('Could not read', path)
            continue
        # A new follower for each picture, so one image cannot affect the next
        linear, angular, debug = DirtFollower().step(frame, 0.0)
        out = os.path.join('dirt_debug', f'{i:03d}_{os.path.basename(path)}')
        cv2.imwrite(out, debug)
        print(f'{path}: linear {linear:.2f}  angular {angular:+.2f}  -> {out}')


def run_live(drive):
    # ROS imports are here so that image testing works without ROS
    import rclpy
    from cv_bridge import CvBridge
    from geometry_msgs.msg import Twist
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    rclpy.init()
    node = rclpy.create_node('dirt_test')
    bridge = CvBridge()
    follower = DirtFollower()
    cmd_pub = node.create_publisher(Twist, '/cmd_vel', 1) if drive else None
    latest = {'msg': None}
    node.create_subscription(Image, '/camera/image_raw',
                             lambda m: latest.update(msg=m), qos_profile_sensor_data)
    saved = 0
    print('Wheels ON' if drive else 'Wheels OFF (dry run)')
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            msg, latest['msg'] = latest['msg'], None
            if msg is None:
                cv2.waitKey(1)
                continue
            frame = bridge.imgmsg_to_cv2(msg, 'bgr8')
            # Use the camera's sim-time stamp, so a slow simulator doesn't upset the D term
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            linear, angular, debug = follower.step(frame, t)
            if drive:
                cmd = Twist()
                cmd.linear.x = float(linear)
                cmd.angular.z = float(angular)
                cmd_pub.publish(cmd)
            cv2.imshow('dirt', debug)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('s'):
                name = f'dirt_frame_{saved:03d}.png'
                cv2.imwrite(name, frame)
                print('saved', name)
                saved += 1
    except KeyboardInterrupt:
        pass
    finally:
        if drive and rclpy.ok():
            cmd_pub.publish(Twist())       # stop the robot
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('images', nargs='*')
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--drive', action='store_true')
    args = parser.parse_args()
    if args.live:
        run_live(args.drive)
    elif args.images:
        test_images(args.images)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()