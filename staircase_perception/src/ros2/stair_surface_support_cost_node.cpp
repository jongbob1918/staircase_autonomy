#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>

#include <functional>
#include <memory>
#include <string>

class StairSurfaceSupportCostNode : public rclcpp::Node
{
public:
    StairSurfaceSupportCostNode() : Node("stair_surface_support_cost_node")
    {
        this->declare_parameter<std::string>(
            "input_topic",
            "/simple_clutter_segmentation_node/segmented_stair_surface");
        this->declare_parameter<std::string>(
            "output_topic",
            "/terrain/support_cost_points");
        this->declare_parameter<double>("support_intensity", 0.0);

        this->get_parameter("input_topic", input_topic_);
        this->get_parameter("output_topic", output_topic_);
        this->get_parameter("support_intensity", support_intensity_);

        support_pub_ =
            this->create_publisher<sensor_msgs::msg::PointCloud2>(output_topic_, 10);
        surface_sub_ =
            this->create_subscription<sensor_msgs::msg::PointCloud2>(
                input_topic_,
                10,
                std::bind(
                    &StairSurfaceSupportCostNode::surfaceCallback,
                    this,
                    std::placeholders::_1));

        RCLCPP_INFO(
            this->get_logger(),
            "Publishing support cost cloud from %s to %s",
            input_topic_.c_str(),
            output_topic_.c_str());
    }

private:
    void surfaceCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
    {
        pcl::PointCloud<pcl::PointXYZI> cloud;
        pcl::fromROSMsg(*msg, cloud);

        for (auto& point : cloud.points) {
            point.intensity = static_cast<float>(support_intensity_);
        }

        sensor_msgs::msg::PointCloud2 out;
        pcl::toROSMsg(cloud, out);
        out.header = msg->header;
        support_pub_->publish(out);
    }

    std::string input_topic_;
    std::string output_topic_;
    double support_intensity_;

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr surface_sub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr support_pub_;
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<StairSurfaceSupportCostNode>());
    rclcpp::shutdown();
    return 0;
}
