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
        if (_options.Has("--force")) Replace(file, content);
        else WriteNew(file, content);
    }

    // Writes a file that may be there already. A symbolic link stays, and the file it leads to is replaced.
    private static void Replace(string file, byte[] content)
    {
        string target = new FileInfo(file).LinkTarget is null ? file : File.ResolveLinkTarget(file, returnFinalTarget: true)!.FullName;
        // An empty file has no contents to lose, and devices such as /dev/null, which must not be replaced, count as empty too.
        if (new FileInfo(target) is not { Exists: true, Length: > 0 }) { File.WriteAllBytes(target, content); return; }

        // Write the new file beside the old one and replace that in one step, so a failure leaves the old one as it was.
        // Its name can't be guessed and it must be new, so nobody can have put a link there that leads elsewhere.
        using (new FileStream(target, FileMode.Open, FileAccess.Write)) { } // replacing would ignore that a file is read-only
        string part = $"{target}.{Convert.ToHexStringLower(RandomNumberGenerator.GetBytes(4))}.part";
        WriteNew(part, content);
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

    // Writes a file that must not be there yet, and leaves nothing behind if that fails.
    private static void WriteNew(string file, byte[] content)
    {
        FileStream stream;
        try { stream = new FileStream(file, FileMode.CreateNew, FileAccess.Write); }
        catch (IOException) when (File.Exists(file)) { throw Exists(file); } // it appeared since Output looked
        try
        {
            using (stream) stream.Write(content);
        }
        catch
        {
            File.Delete(file);
            throw;
        }
    }
}
