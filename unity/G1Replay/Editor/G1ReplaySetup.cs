using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

/// Menu "G1 > Create Replay Scene": a new scene with the robot, floor, light and camera.
public static class G1ReplaySetup
{
    const string Folder = "Assets/G1Replay";

    [MenuItem("G1/Create Replay Scene")]
    public static void Create()
    {
        var model = AssetDatabase.LoadAssetAtPath<TextAsset>($"{Folder}/g1_model.bytes");
        var replay = AssetDatabase.LoadAssetAtPath<TextAsset>($"{Folder}/g1_replay.bytes");
        if (model == null || replay == null)
        {
            Debug.LogError($"Put g1_model.bytes and g1_replay.bytes (from unity/export_replay.py) in {Folder} first.");
            return;
        }
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);

        var robot = new GameObject("G1").AddComponent<G1Replay>();
        robot.model = model;
        robot.replay = replay;
        robot.lightMaterial = MakeMaterial("G1 Light", new Color(0.78f, 0.79f, 0.80f), 0.45f);
        robot.darkMaterial = MakeMaterial("G1 Dark", new Color(0.09f, 0.10f, 0.11f), 0.5f);

        var floor = GameObject.CreatePrimitive(PrimitiveType.Plane);
        floor.name = "Floor";
        floor.transform.localScale = Vector3.one * 5f;  // 50 x 50 m
        floor.GetComponent<MeshRenderer>().sharedMaterial = MakeMaterial("Floor", new Color(0.42f, 0.45f, 0.48f), 0.1f);

        var cam = Camera.main;
        cam.fieldOfView = 35f;
        cam.gameObject.AddComponent<G1FollowCamera>().robot = robot;

        EditorSceneManager.SaveScene(scene, $"{Folder}/G1Replay.unity");
        AssetDatabase.SaveAssets();
        Debug.Log("G1 replay scene created. Press Play.");
    }

    static Material MakeMaterial(string name, Color color, float smoothness)
    {
        string path = $"{Folder}/{name}.mat";
        var mat = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (mat != null) return mat;  // keep any edits made in the Inspector
        // The render pipeline's own default shader, so this works in URP and built-in projects.
        var pipeline = GraphicsSettings.currentRenderPipeline;
        mat = new Material(pipeline != null ? pipeline.defaultShader : Shader.Find("Standard"));
        mat.color = color;
        mat.SetFloat(mat.HasProperty("_Smoothness") ? "_Smoothness" : "_Glossiness", smoothness);
        AssetDatabase.CreateAsset(mat, path);
        return mat;
    }
}
