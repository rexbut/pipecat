# Crée le compte MQTT « everhome » de Pipecat (satellites dans Home Assistant, ha_mqtt.py).
# Un mot de passe aléatoire va dans le Secret pipecat/mqtt-satellite (MQTT_PASSWORD), son
# empreinte (mosquitto_passwd, dans le pod du broker) à la place de __EVERHOME_HASH__ dans
# pi-kube/argocd/mqtt.yaml. Le mot de passe n'est ni affiché ni écrit sur le disque.
#   powershell -ExecutionPolicy Bypass -File creer_compte_mqtt.ps1
$ErrorActionPreference = 'Stop'
$yaml = 'D:\remi.butet\EverHome\pi-kube\argocd\mqtt.yaml'
$text = [IO.File]::ReadAllText($yaml)
if (-not $text.Contains('everhome:__EVERHOME_HASH__')) {
    throw "mqtt.yaml ne contient pas everhome:__EVERHOME_HASH__ (compte déjà créé ?)"
}
$bytes = New-Object byte[] 24
[Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
$password = ($bytes | ForEach-Object { $_.ToString('x2') }) -join ''
$line = kubectl -n mqtt exec deploy/mqtt-mosquitto -- sh -c "f=`$(mktemp) && mosquitto_passwd -b -c `$f everhome $password >/dev/null 2>&1 && cat `$f && rm -f `$f"
$line = ($line | Out-String).Trim()
if ($line -notmatch '^everhome:\S+$') { throw "Empreinte du mot de passe non générée." }
kubectl -n pipecat create secret generic mqtt-satellite --from-literal=MQTT_PASSWORD=$password | Out-Null
$text = $text.Replace('everhome:__EVERHOME_HASH__', $line)
[IO.File]::WriteAllText($yaml, $text, (New-Object Text.UTF8Encoding($false)))
Remove-Variable password, bytes, line
Write-Host "Compte everhome créé : Secret pipecat/mqtt-satellite, empreinte dans mqtt.yaml."
