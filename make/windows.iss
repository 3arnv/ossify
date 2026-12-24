#define Version GetEnv("OSSIFY_VERSION")
[Setup]
AppId={{6E0B0C0A-2E6B-4B6E-9D53-0551F1000001}
AppName=Ossify
AppVersion={#Version}
AppPublisher=Ossify
AppPublisherURL=https://tryossify.com
AppSupportURL=https://tryossify.com/docs.html
VersionInfoVersion={#Version}
DefaultDirName={localappdata}\Programs\Ossify
DefaultGroupName=Ossify
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
LicenseFile=..\LICENSE.txt
SetupIconFile=ossify.ico
UninstallDisplayIcon={app}\ossify.exe
OutputDir=..\dist\out
OutputBaseFilename=ossify-windows-x64-setup
Compression=lzma2/fast
SolidCompression=no
ChangesEnvironment=yes
WizardStyle=modern
CloseApplications=yes

[InstallDelete]
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\app\ossify\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\Ossify"; Filename: "{app}\ossify.exe"; WorkingDir: "{%USERPROFILE}"
Name: "{autodesktop}\Ossify"; Filename: "{app}\ossify.exe"; WorkingDir: "{%USERPROFILE}"; Tasks: desktop

[Tasks]
Name: desktop; Description: "Put Ossify on the desktop"

[Registry]
Root: HKCU; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}"; Check: Missing(ExpandConstant('{app}'))

[Run]
Filename: "{app}\ossify.exe"; Description: "Open Ossify"; WorkingDir: "{%USERPROFILE}"; Flags: nowait postinstall skipifsilent

[Code]
function Missing(Folder: string): Boolean;
var Paths: string;
begin
  Result := True;
  if RegQueryStringValue(HKCU, 'Environment', 'Path', Paths) then
    Result := Pos(';' + Uppercase(Folder) + ';', ';' + Uppercase(Paths) + ';') = 0;
end;

procedure CurUninstallStepChanged(Step: TUninstallStep);
var Paths, Folder: string; Place: Integer;
begin
  if Step <> usPostUninstall then exit;
  Folder := ';' + ExpandConstant('{app}');
  if RegQueryStringValue(HKCU, 'Environment', 'Path', Paths) then begin
    Place := Pos(Uppercase(Folder), Uppercase(Paths));
    if Place > 0 then begin
      Delete(Paths, Place, Length(Folder));
      RegWriteExpandStringValue(HKCU, 'Environment', 'Path', Paths);
    end;
  end;
end;
