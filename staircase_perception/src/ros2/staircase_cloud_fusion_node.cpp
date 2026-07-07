#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "geometry_msgs/msg/transform_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/msg/point_field.hpp"
#include "tf2_eigen/tf2_eigen.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"

namespace
{
struct PointXYZI
{
  float x;
  float y;
  float z;
  float intensity;
};

int fieldOffset(const sensor_msgs::msg::PointCloud2 & cloud, const std::string & name)
{
  for (const auto & field : cloud.fields) {
    if (field.name == name && field.datatype == sensor_msgs::msg::PointField::FLOAT32) {
      return static_cast<int>(field.offset);
    }
  }
  return -1;
}

bool readFloat(const uint8_t * data, const int offset, float & value)
{
  if (offset < 0) {
    return false;
  }
  std::memcpy(&value, data + offset, sizeof(float));
  return true;
}

void writeFloat(uint8_t * data, const int offset, const float value)
{
  std::memcpy(data + offset, &value, sizeof(float));
}
}  // namespace

class StaircaseCloudFusionNode : public rclcpp::Node
{
public:
  StaircaseCloudFusionNode()
  : Node("staircase_cloud_fusion_node"),
    tf_buffer_(this->get_clock()),
    tf_listener_(tf_buffer_)
  {
    target_frame_ = declare_parameter<std::string>("target_frame", "map");
    cloud_a_topic_ = declare_parameter<std::string>("cloud_a_topic", "/corrected_current_pcd");
    cloud_b_topic_ = declare_parameter<std::string>("cloud_b_topic", "/camera0/depth/points");
    output_topic_ = declare_parameter<std::string>("output_topic", "/staircase/fused_points");
    publish_hz_ = declare_parameter<double>("publish_hz", 10.0);
    cloud_b_timeout_sec_ = declare_parameter<double>("cloud_b_timeout_sec", 0.25);
    max_points_ = declare_parameter<int>("max_points", 250000);

    const auto qos = rclcpp::SensorDataQoS();
    cloud_a_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      cloud_a_topic_, qos,
      [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        latest_a_ = msg;
      });
    cloud_b_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      cloud_b_topic_, qos,
      [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        latest_b_ = msg;
      });

    fused_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(output_topic_, 10);
    timer_ = create_wall_timer(
      std::chrono::duration<double>(1.0 / std::max(1.0, publish_hz_)),
      std::bind(&StaircaseCloudFusionNode::publishFusedCloud, this));

    RCLCPP_INFO(
      get_logger(), "Staircase cloud fusion: %s + %s -> %s (%s)",
      cloud_a_topic_.c_str(), cloud_b_topic_.c_str(), output_topic_.c_str(), target_frame_.c_str());
  }

private:
  bool cloudToPoints(
    const sensor_msgs::msg::PointCloud2 & cloud,
    std::vector<PointXYZI> & points,
    const Eigen::Isometry3d & target_from_cloud)
  {
    const int x_offset = fieldOffset(cloud, "x");
    const int y_offset = fieldOffset(cloud, "y");
    const int z_offset = fieldOffset(cloud, "z");
    const int intensity_offset = fieldOffset(cloud, "intensity");

    if (x_offset < 0 || y_offset < 0 || z_offset < 0 || cloud.point_step == 0) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 3000,
        "Skipping cloud with unsupported fields from frame '%s'", cloud.header.frame_id.c_str());
      return false;
    }

    const size_t total_points = static_cast<size_t>(cloud.width) * static_cast<size_t>(cloud.height);
    for (size_t i = 0; i < total_points && points.size() < static_cast<size_t>(max_points_); ++i) {
      const auto * base = cloud.data.data() + i * cloud.point_step;
      float x = 0.0F;
      float y = 0.0F;
      float z = 0.0F;
      float intensity = 0.0F;
      if (!readFloat(base, x_offset, x) || !readFloat(base, y_offset, y) || !readFloat(base, z_offset, z)) {
        continue;
      }
      if (intensity_offset >= 0) {
        readFloat(base, intensity_offset, intensity);
      }
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        continue;
      }

      const Eigen::Vector3d p = target_from_cloud * Eigen::Vector3d(x, y, z);
      points.push_back(PointXYZI{
        static_cast<float>(p.x()),
        static_cast<float>(p.y()),
        static_cast<float>(p.z()),
        intensity});
    }
    return true;
  }

  bool lookupTransform(
    const sensor_msgs::msg::PointCloud2 & cloud,
    Eigen::Isometry3d & target_from_cloud)
  {
    target_from_cloud.setIdentity();
    if (cloud.header.frame_id.empty() || cloud.header.frame_id == target_frame_) {
      return true;
    }

    try {
      const geometry_msgs::msg::TransformStamped tf_msg =
        tf_buffer_.lookupTransform(target_frame_, cloud.header.frame_id, cloud.header.stamp, tf2::durationFromSec(0.05));
      target_from_cloud = tf2::transformToEigen(tf_msg.transform);
      return true;
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "No TF %s <- %s: %s", target_frame_.c_str(), cloud.header.frame_id.c_str(), ex.what());
      return false;
    }
  }

  sensor_msgs::msg::PointCloud2 makeCloud(
    const std_msgs::msg::Header & header,
    const std::vector<PointXYZI> & points)
  {
    sensor_msgs::msg::PointCloud2 out;
    out.header = header;
    out.header.frame_id = target_frame_;
    out.height = 1;
    out.width = static_cast<uint32_t>(points.size());
    out.is_bigendian = false;
    out.is_dense = false;
    out.point_step = 16;
    out.row_step = out.point_step * out.width;
    out.fields.resize(4);

    const char * names[] = {"x", "y", "z", "intensity"};
    for (int i = 0; i < 4; ++i) {
      out.fields[i].name = names[i];
      out.fields[i].offset = static_cast<uint32_t>(i * 4);
      out.fields[i].datatype = sensor_msgs::msg::PointField::FLOAT32;
      out.fields[i].count = 1;
    }

    out.data.resize(static_cast<size_t>(out.row_step));
    for (size_t i = 0; i < points.size(); ++i) {
      auto * base = out.data.data() + i * out.point_step;
      writeFloat(base, 0, points[i].x);
      writeFloat(base, 4, points[i].y);
      writeFloat(base, 8, points[i].z);
      writeFloat(base, 12, points[i].intensity);
    }
    return out;
  }

  void publishFusedCloud()
  {
    sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud_a;
    sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud_b;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      cloud_a = latest_a_;
      cloud_b = latest_b_;
    }

    if (!cloud_a) {
      return;
    }

    std::vector<PointXYZI> points;
    points.reserve(std::min<size_t>(max_points_, 120000));

    Eigen::Isometry3d target_from_a;
    if (!lookupTransform(*cloud_a, target_from_a)) {
      return;
    }
    cloudToPoints(*cloud_a, points, target_from_a);

    if (cloud_b) {
      const rclcpp::Time stamp_a(cloud_a->header.stamp);
      const rclcpp::Time stamp_b(cloud_b->header.stamp);
      const double age = std::abs((stamp_a - stamp_b).seconds());
      if (age <= cloud_b_timeout_sec_) {
        Eigen::Isometry3d target_from_b;
        if (lookupTransform(*cloud_b, target_from_b)) {
          cloudToPoints(*cloud_b, points, target_from_b);
        }
      } else {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 3000,
          "Skipping stale camera cloud: |dt|=%.3fs", age);
      }
    }

    if (points.empty()) {
      return;
    }

    fused_pub_->publish(makeCloud(cloud_a->header, points));
  }

  std::string target_frame_;
  std::string cloud_a_topic_;
  std::string cloud_b_topic_;
  std::string output_topic_;
  double publish_hz_;
  double cloud_b_timeout_sec_;
  int max_points_;

  std::mutex mutex_;
  sensor_msgs::msg::PointCloud2::ConstSharedPtr latest_a_;
  sensor_msgs::msg::PointCloud2::ConstSharedPtr latest_b_;

  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_a_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_b_sub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr fused_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<StaircaseCloudFusionNode>());
  rclcpp::shutdown();
  return 0;
}
