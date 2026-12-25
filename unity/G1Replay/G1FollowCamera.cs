using UnityEngine;

/// Follows the robot from a fixed direction. It ignores the robot's own rocking, so the
/// video shows how steady the walk really is.
public class G1FollowCamera : MonoBehaviour
{
    public G1Replay robot;
    public Vector3 offset = new Vector3(2.4f, 0.7f, 2.4f);
    public float lookHeight = 0.7f;
    public float smoothTime = 0.35f;

    Vector3 focus, velocity;
    bool started;

    void LateUpdate()
    {
        if (robot == null || robot.Pelvis == null) return;
        Vector3 target = robot.Pelvis.position;
        target.y = robot.transform.position.y + lookHeight;
        bool snap = !started || (target - focus).sqrMagnitude > 4f;  // first frame, or the replay looped
        if (snap) velocity = Vector3.zero;
        focus = snap ? target : Vector3.SmoothDamp(focus, target, ref velocity, smoothTime);
        started = true;
        transform.position = focus + offset;
        transform.LookAt(focus);
    }
}
