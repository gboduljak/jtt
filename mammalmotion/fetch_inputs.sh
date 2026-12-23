#!/bin/bash
set -euo pipefail
: "${JTT:?}"
IN=${MAMMALMOTION_INPUTS:-${WORK:?}/data/mammalmotion/inputs}; DL=${MM_DL:-${WORK:?}/data/mammalmotion/dl}
KIT=$JTT/mammalmotion; P=${MM_PARALLEL:-16}
mkdir -p "$IN" "$DL"
case ${1:?release, annotations or videos} in
  release)
    awk '$2 ~ /^mammalnet_data\// {print $2}' "$KIT/inputs.sha256" > "$DL/release_files.txt"
    echo "files: $(wc -l < "$DL/release_files.txt")"
    xargs -a "$DL/release_files.txt" -P "$P" -I{} sh -c '[ -s "$1/$2" ] || { curl -fsS --retry 5 --create-dirs -o "$1/$2.part" "https://storage.googleapis.com/representations4d/$2" && mv "$1/$2.part" "$1/$2"; }' _ "$IN" {}
    cd "$IN" && sha256sum -c --quiet <(grep '  mammalnet_data/' "$KIT/inputs.sha256") && echo RELEASE_OK ;;
  annotations)
    curl -fsS --retry 5 -o "$DL/annotation.tar" https://mammalnet.s3.amazonaws.com/annotation.tar
    echo "055af7e2ae5184af1a292bd1605d7dd09d4937d25d2e81c1b333c654b97caee0  $DL/annotation.tar" | sha256sum -c
    mkdir -p "$IN/mammalnet_videos/annotation" && tar -xf "$DL/annotation.tar" -C "$IN/mammalnet_videos/annotation"
    ls "$IN/mammalnet_videos/annotation/annotation/detection_annotations.json" ;;
  videos)
    URL=https://mammalnet.s3.amazonaws.com/full_video.tar.gz; TOTAL=391903167363; PS=$((3 * 1024 * 1024 * 1024))
    NP=$(( (TOTAL + PS - 1) / PS ))
    awk '$2 ~ /^mammalnet_videos\/full_videos\// {sub("^mammalnet_videos/", "", $2); print $2}' "$KIT/inputs.sha256" \
      > "$DL/video_members.txt"
    part() {
      local i=$1 start=$(( $1 * PS )) end want f have
      end=$(( start + PS - 1 )); [ $end -ge $TOTAL ] && end=$(( TOTAL - 1 )); want=$(( end - start + 1 ))
      f=$(printf "%s/part_%04d" "$DL" "$i")
      for _ in $(seq 1 30); do
        have=$(stat -c %s "$f" 2>/dev/null || echo 0)
        [ "$have" -eq "$want" ] && return 0
        [ "$have" -gt "$want" ] && { : > "$f"; have=0; }
        curl -fsS --retry 5 --retry-delay 5 --speed-limit 100000 --speed-time 60 -r $(( start + have ))-$end "$URL" \
          | dd obs=16M oflag=append conv=notrunc of="$f" status=none || true
      done
      echo "part $i FAILED"; : > "$DL/failed"; return 1
    }
    feed() {
      local i start end want f
      for i in $(seq 0 $(( NP - 1 ))); do
        start=$(( i * PS )); end=$(( start + PS - 1 )); [ $end -ge $TOTAL ] && end=$(( TOTAL - 1 )); want=$(( end - start + 1 ))
        f=$(printf "%s/part_%04d" "$DL" "$i")
        while [ "$(stat -c %s "$f" 2>/dev/null || echo 0)" -ne "$want" ]; do [ -e "$DL/failed" ] && exit 1; sleep 10; done
        cat "$f"
      done
    }
    export -f part; export DL PS TOTAL URL; rm -f "$DL/failed"
    seq 0 $(( NP - 1 )) | xargs -P "$P" -I{} bash -c 'part {}' &
    gunzip=gzip; command -v pigz > /dev/null && gunzip=pigz
    mkdir -p "$IN/mammalnet_videos"
    feed | $gunzip -dc | tar -x -C "$IN/mammalnet_videos" -T "$DL/video_members.txt"
    wait
    echo "videos: $(ls "$IN/mammalnet_videos/full_videos" | wc -l)"
    cd "$IN" && sha256sum -c --quiet <(grep '  mammalnet_videos/' "$KIT/inputs.sha256") && echo VIDEOS_OK \
      && rm -f "$DL"/part_* ;;
  *) echo "release, annotations or videos"; exit 2 ;;
esac
