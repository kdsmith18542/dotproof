using System.Security.Cryptography;
using System.Text;

namespace DotProof.Tools;

internal sealed partial class Commands
{
    // The file an option names for writing. A file that is already there is refused now, before any slow work.
    private string Output(string option, string what)
    {
        string file = Need(option, what);
        if (Directory.Exists(file)) throw new IOException($"{file} is a directory; {option} takes a file.");
        // File.Exists is false for a symbolic link to nothing.
        if (!_options.Has("--force") && (File.Exists(file) || new FileInfo(file).LinkTarget is not null)) throw Exists(file);
        return file;
    }

    private static IOException Exists(string file) => new($"{file} already exists; add --force to overwrite it.");

    private void WriteOutput(string file, string text)
    {
        byte[] content = Encoding.UTF8.GetBytes(text);
        WriteOutput(file, to => to.Write(content));
    }

    private void WriteOutput(string file, Action<Stream> write)
    {
        if (_options.Has("--force")) Replace(file, write);
        else WriteNew(file, write);
    }

    // Writes a file that may be there already. A symbolic link stays, and the file it leads to is replaced.
    private static void Replace(string file, Action<Stream> write)
    {
        string target = FollowLinks(file);
        // An empty file has no contents to lose, and devices such as /dev/null, which must not be replaced, count as empty too.
        if (new FileInfo(target) is not { Exists: true, Length: > 0 })
        {
            using var to = new FileStream(target, FileMode.Create, FileAccess.Write);
            write(to);
            return;
        }

        // Write the new file beside the old one and replace that in one step, so a failure leaves the old one as it was.
        // Its name can't be guessed and it must be new, so nobody can have put a link there that leads elsewhere.
        using (new FileStream(target, FileMode.Open, FileAccess.Write)) { } // replacing would ignore that a file is read-only
        string part = $"{target}.{Convert.ToHexStringLower(RandomNumberGenerator.GetBytes(4))}.part";
        WriteNew(part, write);
        try
        {
            if (!OperatingSystem.IsWindows() && !OperatingSystem.IsBrowser()) File.SetUnixFileMode(part, File.GetUnixFileMode(target));
            File.Move(part, target, overwrite: true);
        }
        catch
        {
            File.Delete(part);
            throw;
        }
    }

    // The file that opening this one leads to. On Unix, File.ResolveLinkTarget gives another one in two cases: it looks for a
    // relative target from / if the link is given by its bare name, and it drops "name/.." even if name is a link to a
    // directory elsewhere. So this follows every part of the path in turn, as the system does.
    private static string FollowLinks(string file)
    {
        if (new FileInfo(file).LinkTarget is null) return file;
        string path = Path.GetFullPath(file), at = "/";
        if (OperatingSystem.IsWindows()) return File.ResolveLinkTarget(path, returnFinalTarget: true)!.FullName;
        var parts = new Stack<string>(Enumerable.Reverse(path.Split('/')));
        int links = 0;
        while (parts.TryPop(out string? part))
        {
            if (part is "" or ".") continue;
            if (part == "..") { at = Path.GetDirectoryName(at) ?? "/"; continue; }
            string next = Path.Combine(at, part);
            if (new FileInfo(next).LinkTarget is not { } link) { at = next; continue; }
            if (++links > 40) throw new IOException($"{file} leads through too many symbolic links.");
            if (link.StartsWith('/')) at = "/";
            foreach (string p in Enumerable.Reverse(link.Split('/'))) parts.Push(p);
        }
        // The system may refuse a link that can be read, such as another user's in /tmp, so let it open the file by this name too.
        using (new FileStream(file, FileMode.OpenOrCreate, FileAccess.Write)) { }
        return File.Exists(at) ? at : throw new IOException($"{file} leads to {at}, which isn't there.");
    }

    // Writes a file that must not be there yet, and leaves nothing behind if that fails.
    private static void WriteNew(string file, Action<Stream> write)
    {
        FileStream stream;
        try { stream = new FileStream(file, FileMode.CreateNew, FileAccess.Write); }
        catch (IOException) when (File.Exists(file)) { throw Exists(file); } // it appeared since Output looked
        try
        {
            using (stream) write(stream);
        }
        catch
        {
            File.Delete(file);
            throw;
        }
    }
}
