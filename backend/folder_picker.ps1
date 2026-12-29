[CmdletBinding()]
param([long]$OwnerHandle = 0)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

try {
    Add-Type @'
using System;
using System.Runtime.InteropServices;

[ComImport, Guid("DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7")]
internal class FileOpenDialog { }

[ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("42F85136-DB7E-439C-85F1-E4075D135FC8")]
internal interface IFileDialog {
    [PreserveSig] int Show(IntPtr parent);
    int SetFileTypes(uint count, IntPtr specs);
    int SetFileTypeIndex(uint index);
    int GetFileTypeIndex(out uint index);
    int Advise(IntPtr events, out uint cookie);
    int Unadvise(uint cookie);
    [PreserveSig] int SetOptions(uint options);
    [PreserveSig] int GetOptions(out uint options);
    int SetDefaultFolder(IShellItem folder);
    int SetFolder(IShellItem folder);
    int GetFolder(out IShellItem folder);
    int GetCurrentSelection(out IShellItem item);
    int SetFileName([MarshalAs(UnmanagedType.LPWStr)] string name);
    int GetFileName(out IntPtr name);
    [PreserveSig] int SetTitle([MarshalAs(UnmanagedType.LPWStr)] string title);
    int SetOkButtonLabel([MarshalAs(UnmanagedType.LPWStr)] string text);
    int SetFileNameLabel([MarshalAs(UnmanagedType.LPWStr)] string label);
    [PreserveSig] int GetResult(out IShellItem item);
}

[ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("43826D1E-E718-42EE-BC55-A1E261C37BFE")]
internal interface IShellItem {
    int BindToHandler(IntPtr context, ref Guid handler, ref Guid riid, out IntPtr result);
    int GetParent(out IShellItem parent);
    [PreserveSig] int GetDisplayName(uint form, out IntPtr name);
}

public static class ModernFolderPicker {
    public static string Pick(long ownerHandle) {
        const uint PickFolders = 0x20;
        const uint ForceFileSystem = 0x40;
        const uint PathMustExist = 0x800;
        const uint FileSystemPath = 0x80058000;
        const int Cancelled = unchecked((int)0x800704C7);
        IFileDialog dialog = (IFileDialog)new FileOpenDialog();
        try {
            uint options;
            Marshal.ThrowExceptionForHR(dialog.GetOptions(out options));
            Marshal.ThrowExceptionForHR(dialog.SetOptions(options | PickFolders | ForceFileSystem | PathMustExist));
            Marshal.ThrowExceptionForHR(dialog.SetTitle("Choose a sample library folder"));
            int shown = dialog.Show(new IntPtr(ownerHandle));
            if (shown == Cancelled) return null;
            Marshal.ThrowExceptionForHR(shown);
            IShellItem item;
            Marshal.ThrowExceptionForHR(dialog.GetResult(out item));
            try {
                IntPtr path;
                Marshal.ThrowExceptionForHR(item.GetDisplayName(FileSystemPath, out path));
                try { return Marshal.PtrToStringUni(path); }
                finally { Marshal.FreeCoTaskMem(path); }
            } finally { Marshal.ReleaseComObject(item); }
        } finally { Marshal.ReleaseComObject(dialog); }
    }
}
'@

    $selected = [ModernFolderPicker]::Pick($OwnerHandle)
    [Console]::Write([string]$selected)
} catch {
    [Console]::Error.Write($_.Exception.Message)
    exit 1
}
