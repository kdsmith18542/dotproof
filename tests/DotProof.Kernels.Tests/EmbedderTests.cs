using System.Buffers.Binary;
using System.Text;
using DotProof.Model;
using DotProof.Model.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>Vectors from the last token's final activations, and weight files without "model." in their tensor names.</summary>
public class EmbedderTests
{
    private static readonly int[] Tokens = [.. Enumerable.Range(0, 80).Select(i => (i * 37 + 5) % 512)]; // the model's whole context

    [Fact]
    public void Every_path_and_thread_count_gives_the_same_vector()
    {
        int[] expected = new Embedder(SyntheticQwen3.Model, 80).Embed(Tokens);
        Assert.Equal(64, expected.Length);
        Assert.Contains(expected, v => v != 0);
        foreach (IsaPath path in Int8MatMul.SupportedPaths())
            foreach (int threads in new[] { 1, 3 })
                Assert.Equal(expected, new Embedder(SyntheticQwen3.Model, 80, path, threads).Embed(Tokens));
    }

    [Fact]
    public void The_vector_is_the_last_tokens_however_the_text_is_batched_and_nothing_carries_over()
    {
        var t = new Transformer(SyntheticQwen3.Model);
        for (int p = 0; p < Tokens.Length; p++) t.Forward([Tokens[p]], p, []);
        var oneByOne = new int[64];
        t.BatchHidden(0, oneByOne);
        var embedder = new Embedder(SyntheticQwen3.Model, 80);
        embedder.Embed([9, 8, 7]);
        Assert.Equal(oneByOne, embedder.Embed(Tokens));
        Assert.NotEqual(oneByOne, embedder.Embed(Tokens.AsSpan(0, 79)));
    }

    [Fact]
    public void The_classifier_reads_this_vector()
    {
        QuantizedModel m = SyntheticQwen3.Model;
        var t = new Transformer(m);
        var hidden = new int[64];
        int[] logits = new int[512], again = new int[512];
        t.Forward(Tokens, 0, logits);
        t.BatchHidden(Tokens.Length - 1, hidden);
        Linear.ApplySplit(IsaPath.Scalar, m.Classifier, hidden, again, 1, 1, new Scratch());
        Assert.Equal(logits, again);
    }

    [Fact]
    public void Wrong_sizes_are_refused()
    {
        var e = new Embedder(SyntheticQwen3.Model, 4);
        Assert.Throws<ArgumentException>(() => e.Embed([]));
        Assert.Throws<ArgumentException>(() => e.Embed([1, 2, 3, 4, 5]));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Embedder(SyntheticQwen3.Model, 0));
        var t = new Transformer(SyntheticQwen3.Model);
        Assert.Throws<ArgumentOutOfRangeException>(() => t.BatchHidden(0, new int[64]));
        t.Forward([1], 0, []);
        Assert.Throws<ArgumentException>(() => t.BatchHidden(0, new int[63]));
    }

    [Fact]
    public void Many_texts_give_the_vectors_they_give_alone_whatever_the_threads()
    {
        int[][] texts = [[9, 8, 7], Tokens, [1], Tokens[..30], [3, 4]];
        int[][] alone = [.. texts.Select(t => new Embedder(SyntheticQwen3.Model, 80).Embed(t))];
        foreach (int threads in new[] { 1, 2, 5, 11 })
        {
            var all = new int[texts.Length][];
            Embedder.EmbedAll(SyntheticQwen3.Model, texts, (i, v) => { Assert.Null(all[i]); all[i] = v; }, Int8MatMul.SupportedPaths().Last(), threads);
            Assert.Equal(alone, all);
        }
        Embedder.EmbedAll(SyntheticQwen3.Model, [], (_, _) => Assert.Fail("There are no texts."));
        Assert.ThrowsAny<ArgumentException>(() => Embedder.EmbedAll(SyntheticQwen3.Model, [[1], []], (_, _) => { }, maxThreads: 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => Embedder.EmbedAll(SyntheticQwen3.Model, texts, (_, _) => { }, maxThreads: 0));
    }

    [Fact]
    public void Cutting_a_text_keeps_the_tokens_that_end_it()
    {
        int[] tokens = [1, 2, 3, 4, 98, 99];
        Assert.Equal(tokens, Embedder.Cut(tokens, 0, 2));
        Assert.Equal(tokens, Embedder.Cut(tokens, 6, 2));
        Assert.Equal([1, 2, 3, 98, 99], Embedder.Cut(tokens, 5, 2));
        Assert.Equal([1, 98, 99], Embedder.Cut(tokens, 3, 2));
        Assert.Equal([1, 2, 3], Embedder.Cut(tokens, 3, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => Embedder.Cut(tokens, 2, 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => Embedder.Cut(tokens, -1, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => Embedder.Cut(tokens, 3, -1));
    }

    [Fact]
    public void A_file_without_the_model_prefix_gives_the_same_model()
    {
        ModelConfig config = HuggingFaceLlama.ParseConfig(Encoding.UTF8.GetBytes(SyntheticQwen3.Config)).Config;
        byte[] file = SyntheticQwen3.ModelFile();
        QuantizedModel Load(Func<string, string> rename)
        {
            using SafetensorsFile f = new(new MemoryStream(Rename(file, rename)));
            return QuantizedModel.FromSafetensors(f, config);
        }
        Assert.Equal(SyntheticQwen3.QuantizedSha256, Load(h => h.Replace("\"model.", "\"", StringComparison.Ordinal)).Sha256());
        // Only a file where every name lacks it: half and half is damage.
        var e = Assert.Throws<InvalidDataException>(() => Load(h => h.Replace("\"model.embed", "\"embed", StringComparison.Ordinal)));
        Assert.Contains("model.embed_tokens.weight is missing", e.Message);
    }

    private static byte[] Rename(byte[] file, Func<string, string> rename)
    {
        int length = (int)BinaryPrimitives.ReadUInt64LittleEndian(file);
        byte[] header = Encoding.UTF8.GetBytes(rename(Encoding.UTF8.GetString(file, 8, length)));
        var prefix = new byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(prefix, (ulong)header.Length);
        return [.. prefix, .. header, .. file[(8 + length)..]];
    }
}
