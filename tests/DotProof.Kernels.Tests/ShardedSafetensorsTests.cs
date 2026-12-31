using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using DotProof.Model;
using DotProof.Model.Conformance;
using DotProof.Receipts;

namespace DotProof.Kernels.Tests;

/// <summary>
/// Weights split over several files give the same integer model as one file, and an index that is broken, reaches
/// outside its folder or disagrees with the files is refused.
/// </summary>
public class ShardedSafetensorsTests
{
    private const string First = "model-00001-of-00003.safetensors", Second = "model-00002-of-00003.safetensors";

    private static ModelConfig Config => HuggingFaceLlama.ParseConfig(Encoding.UTF8.GetBytes(SyntheticSafetensors.Config), activationBits: 8).Config;

    private static ShardedSafetensors Open(byte[] index, IReadOnlyDictionary<string, byte[]> shards) => new(index, name => new MemoryStream(shards[name]));

    // Opens the built-in model's shards after a change to the index and the files.
    private static string Refused(Action<JsonObject, Dictionary<string, byte[]>> change)
    {
        (byte[] index, IReadOnlyDictionary<string, byte[]> shards) = SyntheticSafetensors.Shards("BF16");
        JsonObject root = JsonNode.Parse(index)!.AsObject();
        var files = new Dictionary<string, byte[]>(shards);
        change(root, files);
        return Assert.Throws<InvalidDataException>(() => Open(Encoding.UTF8.GetBytes(root.ToJsonString()), files)).Message;
    }

    private static string RefusedIndex(string json) => Assert.Throws<InvalidDataException>(() => new ShardedSafetensors(Encoding.UTF8.GetBytes(json), _ => throw new InvalidOperationException("opened a file"))).Message;

    [Theory]
    [InlineData("F32")]
    [InlineData("BF16")]
    public void Shards_give_the_same_integer_model_as_one_file(string dtype) =>
        Assert.Equal(SyntheticSafetensors.QuantizedSha256(dtype), SyntheticSafetensors.LoadSharded(dtype).Sha256());

    [Fact]
    public void The_recorded_hash_is_that_of_the_sha256sum_listing()
    {
        (byte[] index, IReadOnlyDictionary<string, byte[]> shards) = SyntheticSafetensors.Shards("BF16");
        string listing = string.Concat(shards.OrderBy(s => s.Key, StringComparer.Ordinal).Select(s => $"{Convert.ToHexStringLower(SHA256.HashData(s.Value))}  {s.Key}\n"));
        using ShardedSafetensors files = Open(index, shards);
        ReceiptModel model = ReceiptModel.FromHuggingFace(files, Config, [1, 2, 3]);
        Assert.Equal(SHA256.HashData(Encoding.ASCII.GetBytes(listing)), model.ModelSha256);
        // Pinned: receipts record it, so it must never change.
        Assert.Equal("80d7e761597b9298662a9652bd26bf469693fda75d28a18f15a8c2eb20dc8046", Convert.ToHexStringLower(model.ModelSha256));
        Assert.Equal(shards.Values.Sum(f => (long)f.Length), files.Length);
        Assert.Equal(shards.Keys.Order(StringComparer.Ordinal), files.Shards);

        // The order of the index and its metadata don't count.
        JsonObject root = JsonNode.Parse(index)!.AsObject();
        root["metadata"] = "anything";
        root["weight_map"] = new JsonObject(root["weight_map"]!.AsObject().Reverse().Select(p => KeyValuePair.Create(p.Key, p.Value?.DeepClone())));
        using ShardedSafetensors same = Open(Encoding.UTF8.GetBytes(root.ToJsonString()), shards);
        Assert.Equal(model.ModelSha256, same.Sha256());
    }

    [Fact]
    public void Files_on_disk_are_found_beside_the_index()
    {
        string folder = Directory.CreateTempSubdirectory("dotproof-shards-").FullName;
        try
        {
            (byte[] index, IReadOnlyDictionary<string, byte[]> shards) = SyntheticSafetensors.Shards("F32");
            string path = Path.Combine(folder, "model.safetensors.index.json");
            File.WriteAllBytes(path, index);
            foreach ((string name, byte[] file) in shards) File.WriteAllBytes(Path.Combine(folder, name), file);
            using (ISafetensors files = ISafetensors.Open(path))
                Assert.Equal(SyntheticSafetensors.QuantizedSha256("F32"), QuantizedModel.FromSafetensors(files, Config).Sha256());
            using (ISafetensors one = ISafetensors.Open(Path.Combine(folder, First))) Assert.IsType<SafetensorsFile>(one);

            File.Delete(Path.Combine(folder, Second));
            Assert.Throws<FileNotFoundException>(() => ISafetensors.Open(path));
            using (FileStream big = File.OpenWrite(path)) big.SetLength(ShardedSafetensors.MaxIndexBytes + 1L);
            Assert.Contains("at most", Assert.Throws<InvalidDataException>(() => ISafetensors.Open(path)).Message);
        }
        finally
        {
            Directory.Delete(folder, recursive: true); // also shows that refused files were closed, on Windows
        }
    }

    [Theory]
    [InlineData("../model.safetensors")]
    [InlineData("..\\\\model.safetensors")]
    [InlineData("/etc/model.safetensors")]
    [InlineData("C:model.safetensors")]
    [InlineData("sub/model.safetensors")]
    [InlineData("model.safetensors:stream.safetensors")]
    [InlineData(".safetensors")]
    [InlineData("..safetensors")]
    [InlineData("model.bin")]
    [InlineData("model.safetensors ")]
    [InlineData("mod\\u0000el.safetensors")]
    [InlineData("mod\\nel.safetensors")]
    [InlineData("mod\\u00e9l.safetensors")]
    [InlineData("\\ud800.safetensors")]
    [InlineData("")]
    public void An_index_cannot_name_anything_but_a_plain_file(string name) =>
        Assert.Contains("plain name", RefusedIndex($"{{\"weight_map\":{{\"a\":\"{name}\"}}}}"));

    [Fact]
    public void Broken_indexes_are_refused_before_any_file_is_opened()
    {
        Assert.Contains("not valid JSON", RefusedIndex(""));
        Assert.Contains("not valid JSON", RefusedIndex(new string('[', 1000)));
        Assert.Contains("not a JSON object", RefusedIndex("[]"));
        Assert.Contains("no weight_map", RefusedIndex("{}"));
        Assert.Contains("not a JSON object", RefusedIndex("{\"weight_map\":null}"));
        Assert.Contains("plain name", RefusedIndex("{\"weight_map\":{\"a\":1}}"));
        Assert.Contains("plain name", RefusedIndex($"{{\"weight_map\":{{\"a\":\"{new string('a', 250)}.safetensors\"}}}}"));
        Assert.Contains("twice", RefusedIndex("{\"weight_map\":{\"a\":\"x.safetensors\",\"\\u0061\":\"y.safetensors\"}}"));
        Assert.Contains("twice", RefusedIndex("{\"weight_map\":{},\"weight_map\":{}}"));
        Assert.Contains("more than 512 files", RefusedIndex("{\"weight_map\":{" + string.Join(',', Enumerable.Range(0, 513).Select(i => $"\"{i}\":\"{i}.safetensors\"")) + "}}"));
        Assert.Contains("at most", RefusedIndex(new string(' ', ShardedSafetensors.MaxIndexBytes + 1)));
    }

    [Fact]
    public void Shards_must_hold_exactly_what_the_index_says()
    {
        Assert.Contains("the index doesn't say so", Refused((root, _) => root["weight_map"]!.AsObject().Remove("model.norm.weight")));
        Assert.Contains("nothing.weight, but it doesn't", Refused((root, _) => root["weight_map"]!["nothing.weight"] = First));
        Assert.Contains("but", Refused((root, _) => root["weight_map"]!["lm_head.weight"] = Second)); // it is in the first
        Assert.Contains("but", Refused((_, files) => files[Second] = files[First])); // every tensor of the first a second time
        Assert.Contains(Second + ": ", Refused((_, files) => files[Second] = files[Second][..^1]));
        Assert.Contains(Second + ": The", Refused((_, files) => files[Second] = []));

        // No tensors at all is a valid index of no model.
        using var none = new ShardedSafetensors("{\"weight_map\":{}}"u8.ToArray(), _ => throw new InvalidOperationException());
        Assert.Contains("is missing", HuggingFaceLlama.Problem(none, Config));
    }

    [Fact]
    public void Every_file_is_closed_when_one_is_refused_and_when_disposed()
    {
        (byte[] index, IReadOnlyDictionary<string, byte[]> shards) = SyntheticSafetensors.Shards("BF16");
        var opened = new List<MemoryStream>();
        Stream Track(byte[] file)
        {
            opened.Add(new MemoryStream(file));
            return opened[^1];
        }
        new ShardedSafetensors(index, name => Track(shards[name])).Dispose();
        Assert.Equal(3, opened.Count);
        Assert.All(opened, s => Assert.False(s.CanRead));
        opened.Clear();
        Assert.Throws<InvalidDataException>(() => new ShardedSafetensors(index, name => Track(name == Second ? shards[name][..^1] : shards[name])));
        Assert.True(opened.Count >= 2);
        Assert.All(opened, s => Assert.False(s.CanRead));
    }

    [Fact]
    public void Only_its_own_tensors_can_be_read()
    {
        (byte[] index, IReadOnlyDictionary<string, byte[]> shards) = SyntheticSafetensors.Shards("BF16");
        using ShardedSafetensors files = Open(index, shards), other = Open(index, shards);
        var bits = new uint[64];
        files.ReadFloatBits(files.Tensors["model.norm.weight"], 0, bits);
        Assert.Throws<ArgumentException>(() => files.ReadFloatBits(other.Tensors["model.norm.weight"], 0, bits));
    }

    [Fact]
    public void Every_changed_index_is_read_or_refused_cleanly()
    {
        byte[] a = SyntheticSafetensors.Assemble("{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}", new byte[2]);
        byte[] b = SyntheticSafetensors.Assemble("{\"b\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}", new byte[2]);
        byte[] good = Encoding.UTF8.GetBytes("{\"metadata\":{\"total_size\":4},\"weight_map\":{\"a\":\"x.safetensors\",\"b\":\"y.safetensors\"}}");
        Stream Find(string name) => name switch { "x.safetensors" => new MemoryStream(a), "y.safetensors" => new MemoryStream(b), _ => throw new FileNotFoundException() };
        using (var ok = new ShardedSafetensors(good, Find)) Assert.Equal(2, ok.Tensors.Count);
        for (int n = 0; n < good.Length; n++) Assert.Throws<InvalidDataException>(() => new ShardedSafetensors(good[..n], Find));
        for (int i = 0; i < good.Length; i++)
        {
            for (int v = 0; v < 256; v++)
            {
                byte[] bad = [.. good];
                bad[i] = (byte)v;
                try
                {
                    using var files = new ShardedSafetensors(bad, Find);
                    Assert.Equal(["a", "b"], files.Tensors.Keys.Order());
                }
                catch (Exception e) when (e is InvalidDataException or FileNotFoundException) { }
            }
        }
    }
}
