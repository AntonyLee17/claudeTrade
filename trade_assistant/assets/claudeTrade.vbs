' claudeTrade - uruchamia bota i panel BEZ okna konsoli.
' Bot dziala w tle (ukryty start_bot.bat). Wylaczenie: przycisk "Wylacz bota" w panelu.
' Logi bota: output\bot.log
Option Explicit
Dim fso, sh, root, url, i
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
root = fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName))
url = "http://127.0.0.1:8765"
sh.CurrentDirectory = root

If Not fso.FileExists(root & "\.env") Then
  MsgBox "Brak pliku .env w folderze:" & vbCrLf & root & vbCrLf & vbCrLf & _
    "Otworz folder z Twoim .env, wpisz cmd w pasku adresu i uruchom:" & vbCrLf & "python main.py ikona", _
    vbExclamation, "claudeTrade"
  WScript.Quit 1
End If

If Not Alive() Then
  sh.Run "cmd /c """ & root & "\start_bot.bat""", 0, False
  For i = 1 To 90
    WScript.Sleep 2000
    If Alive() Then Exit For
  Next
  If Not Alive() Then
    MsgBox "Bot nie wystartowal w 3 minuty." & vbCrLf & "Zobacz plik z bledami:" & vbCrLf & _
      root & "\output\bot.log", vbExclamation, "claudeTrade"
    WScript.Quit 1
  End If
End If

On Error Resume Next
sh.Run "msedge --app=" & url & " --window-size=1450,920", 1, False
If Err.Number <> 0 Then
  Err.Clear
  sh.Run url, 1, False
End If

Function Alive()
  Dim http
  Alive = False
  On Error Resume Next
  Set http = CreateObject("MSXML2.ServerXMLHTTP.6.0")
  http.setTimeouts 1000, 1000, 2000, 2000
  http.Open "GET", url & "/api/ping", False
  http.Send
  If Err.Number = 0 Then
    If http.Status = 200 Then Alive = True
  End If
  Err.Clear
End Function
