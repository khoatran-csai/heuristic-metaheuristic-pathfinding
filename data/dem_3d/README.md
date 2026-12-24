# DEM 3D

`christmas_island.npy`: DEM thật 879 x 1045 (float32, độ cao mét) của một vùng Christmas Island,
chuyển từ `ChrismasTerrain.tif` trong https://github.com/duongpm/SPSO (commit `30bcef2`) bằng
`scripts/fetch_christmas_dem.py` (kiểm tra SHA-256 của file gốc). Theo paper, dữ liệu gốc là
*Digital elevation model (DEM) of Australia derived from LiDAR 5 metre grid*,
Commonwealth of Australia / Geoscience Australia, Canberra, 2015.
Giống mã MATLAB tham chiếu, một ô lưới được tính là một đơn vị chiều dài.

Giấy phép phân phối lại kèm theo repository nguồn:

```text
This program is developed by Manh Duong Phung. Some parts of the code
are based on the particle swarm optimization source code written by Yarpiz (www.yarpiz.com).

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in
      the documentation and/or other materials provided with the distribution

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```
