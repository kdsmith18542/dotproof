using System.Globalization;
using System.Text;

namespace DotProof.Model;

/// <summary>
/// Unicode's composed form (NFC), which Qwen's tokenizer puts text into first: "e" and a combining accent become "é".
/// </summary>
/// <remarks>
/// .NET has this too, but there it comes from the operating system's Unicode library, so its answer for newer characters
/// depends on the machine. This one has its own data (<see cref="NfcData"/>), the same as Hugging Face's tokenizers 0.22.1.
/// </remarks>
internal static class Nfc
{
    private const int SBase = 0xAC00, LBase = 0x1100, VBase = 0x1161, TBase = 0x11A7, LCount = 19, VCount = 21, TCount = 28, SCount = LCount * VCount * TCount;

    private static readonly Dictionary<int, int[]> Decomposed = []; // one step
    private static readonly Dictionary<(int, int), int> Composed = [];
    private static readonly Dictionary<int, byte> Classes = [];

    static Nfc()
    {
        static int Hex(string s) => int.Parse(s, NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture);
        foreach (string entry in NfcData.Decompositions.Split(';', StringSplitOptions.RemoveEmptyEntries))
        {
            int at = entry.AsSpan().IndexOfAny('=', '!'), c = Hex(entry[..at]);
            int[] parts = Array.ConvertAll(entry[(at + 1)..].Split(' '), Hex);
            Decomposed.Add(c, parts);
            if (entry[at] == '=') Composed.Add((parts[0], parts[1]), c);
        }
        foreach (string entry in NfcData.Classes.Split(';', StringSplitOptions.RemoveEmptyEntries))
        {
            string[] halves = entry.Split(':'), range = halves[0].Split('-');
            for (int c = Hex(range[0]); c <= Hex(range[^1]); c++) Classes.Add(c, byte.Parse(halves[1], CultureInfo.InvariantCulture));
        }
    }

    /// <summary>The text's composed form. It must not have half of a surrogate pair.</summary>
    public static string Normalize(string text)
    {
        if (!text.AsSpan().ContainsAnyExceptInRange('\0', '\u02FF')) return text; // nothing below U+0300 changes or combines

        var points = new List<int>(text.Length);
        foreach (Rune r in text.EnumerateRunes()) Decompose(r.Value, points);
        Order(points);
        Compose(points);
        var result = new StringBuilder(text.Length);
        foreach (int c in points) result.Append(new Rune(c).ToString());
        return result.ToString();
    }

    private static int ClassOf(int c) => Classes.GetValueOrDefault(c);

    private static void Decompose(int c, List<int> into)
    {
        int s = c - SBase;
        if (s is >= 0 and < SCount)
        {
            into.Add(LBase + s / (VCount * TCount));
            into.Add(VBase + s % (VCount * TCount) / TCount);
            if (s % TCount != 0) into.Add(TBase + s % TCount);
        }
        else if (Decomposed.TryGetValue(c, out int[]? parts)) foreach (int p in parts) Decompose(p, into);
        else into.Add(c);
    }

    // Sorts each run of combining characters by class, keeping the order within a class.
    private static void Order(List<int> points)
    {
        for (int i = 0; i < points.Count; i++)
        {
            int start = i;
            while (i < points.Count && ClassOf(points[i]) != 0) i++;
            if (i - start < 2) continue;
            int[] sorted = [.. points[start..i].OrderBy(ClassOf)]; // OrderBy is stable
            for (int k = 0; k < sorted.Length; k++) points[start + k] = sorted[k];
        }
    }

    // Joins each character to the last one of class 0 if they have a composed form and nothing between them blocks it.
    private static void Compose(List<int> points)
    {
        int starter = -1, count = 0, last = 0; // last: the class of the character before, if it was kept after the starter
        foreach (int c in points.ToArray())
        {
            int k = ClassOf(c);
            bool adjacent = starter == count - 1;
            if (starter >= 0 && (adjacent || (last < k && last != 0)) && Pair(points[starter], c) is int joined)
            {
                points[starter] = joined;
                continue;
            }
            if (k == 0) starter = count;
            last = k;
            points[count++] = c;
        }
        points.RemoveRange(count, points.Count - count);
    }

    private static int? Pair(int a, int b)
    {
        if (a - LBase is >= 0 and < LCount && b - VBase is >= 0 and < VCount) return SBase + ((a - LBase) * VCount + b - VBase) * TCount;
        if (a - SBase is >= 0 and < SCount && (a - SBase) % TCount == 0 && b - TBase is > 0 and < TCount) return a + b - TBase;
        return Composed.TryGetValue((a, b), out int c) ? c : null;
    }
}
