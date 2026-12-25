using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using UnityEngine;
using UnityEngine.Rendering;

/// Plays back a G1 walk recorded in MuJoCo (unity/export_replay.py). No Unity physics:
/// every body pose comes from the recording. The files are already in Unity axes.
public class G1Replay : MonoBehaviour
{
    public TextAsset model;   // g1_model.bytes
    public TextAsset replay;  // g1_replay.bytes
    public Material lightMaterial;
    public Material darkMaterial;
    [Range(0f, 2f)] public float speed = 1f;
    public bool loop = true;

    public Transform Pelvis => bodies != null && bodies.Length > 0 ? bodies[0] : null;
    public Vector3 Command { get; private set; }  // forward m/s, left m/s, turn rad/s (left positive)
    public float Duration => frames > 1 ? (frames - 1) * dt : 0f;
    public float PlayTime { get; set; }

    Transform[] bodies;
    readonly List<Mesh> meshes = new List<Mesh>();
    int frames, bodyCount;
    float dt;
    float[] commands, poses;  // poses: frame, body, (px py pz qx qy qz qw)

    void Awake()
    {
        LoadModel();
        LoadReplay();
        Show(0f);
    }

    void Update()
    {
        if (frames < 2) return;
        PlayTime += Time.deltaTime * speed;
        if (PlayTime > Duration) PlayTime = loop ? PlayTime % Duration : Duration;
        Show(PlayTime);
    }

    void OnDestroy()
    {
        foreach (var m in meshes) Destroy(m);
    }

    public Transform FindBody(string bodyName)
    {
        return Array.Find(bodies, b => b.name == bodyName);
    }

    /// Pose the robot at a time in seconds, blending between the 50 Hz frames.
    public void Show(float time)
    {
        float f = Mathf.Clamp(time / dt, 0f, frames - 1);
        int a = Mathf.Min((int)f, frames - 2), b = a + 1;
        float t = f - a;
        for (int i = 0; i < bodyCount; i++)
        {
            int pa = (a * bodyCount + i) * 7, pb = (b * bodyCount + i) * 7;
            bodies[i].localPosition = Vector3.Lerp(Position(pa), Position(pb), t);
            bodies[i].localRotation = Quaternion.Slerp(Rotation(pa), Rotation(pb), t);
        }
        Command = new Vector3(commands[a * 3], commands[a * 3 + 1], commands[a * 3 + 2]);
    }

    Vector3 Position(int i) => new Vector3(poses[i], poses[i + 1], poses[i + 2]);
    Quaternion Rotation(int i) => new Quaternion(poses[i + 3], poses[i + 4], poses[i + 5], poses[i + 6]);

    void LoadModel()
    {
        using var r = Open(model, "G1MD");
        bodies = new Transform[r.ReadInt32()];
        for (int i = 0; i < bodies.Length; i++)
        {
            bodies[i] = new GameObject(r.ReadString()).transform;
            bodies[i].SetParent(transform, false);
        }
        int count = r.ReadInt32();
        for (int k = 0; k < count; k++)
        {
            int body = r.ReadInt32();
            var part = new GameObject(r.ReadString());
            float[] rgba = Read<float>(r, 4);
            int vertexCount = r.ReadInt32(), indexCount = r.ReadInt32();
            var mesh = new Mesh { name = part.name, indexFormat = IndexFormat.UInt32 };
            mesh.SetVertices(Read<Vector3>(r, vertexCount));
            mesh.SetNormals(Read<Vector3>(r, vertexCount));
            mesh.SetIndices(Read<int>(r, indexCount), MeshTopology.Triangles, 0);
            meshes.Add(mesh);
            part.transform.SetParent(bodies[body], false);
            part.AddComponent<MeshFilter>().sharedMesh = mesh;
            bool dark = rgba[0] + rgba[1] + rgba[2] < 1.2f;
            part.AddComponent<MeshRenderer>().sharedMaterial = dark ? darkMaterial : lightMaterial;
        }
    }

    void LoadReplay()
    {
        using var r = Open(replay, "G1RP");
        frames = r.ReadInt32();
        bodyCount = r.ReadInt32();
        dt = r.ReadSingle();
        if (bodyCount != bodies.Length)
            throw new InvalidDataException("g1_model.bytes and g1_replay.bytes don't match; export both again.");
        commands = Read<float>(r, frames * 3);
        poses = Read<float>(r, frames * bodyCount * 7);
    }

    static BinaryReader Open(TextAsset asset, string magic)
    {
        if (asset == null) throw new InvalidOperationException($"G1Replay: the {magic} file is not assigned.");
        var r = new BinaryReader(new MemoryStream(asset.bytes));
        if (new string(r.ReadChars(4)) != magic || r.ReadInt32() != 1)
            throw new InvalidDataException($"{asset.name} is not a version 1 {magic} file.");
        return r;
    }

    static T[] Read<T>(BinaryReader r, int count) where T : struct
    {
        var items = new T[count];
        var bytes = MemoryMarshal.AsBytes(items.AsSpan());
        if (r.Read(bytes) != bytes.Length) throw new EndOfStreamException("G1 file is cut short; export it again.");
        return items;
    }
}
