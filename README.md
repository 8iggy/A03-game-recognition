# A03 游戏识别项目

面向王者荣耀录像的本地视觉分析工具。包含视频采集、小地图和阵容识别、状态跟踪、经济与兵线估计、复盘和副屏界面。建议使用 Windows 和 Python 3.11 虚拟环境。

~~~sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python main.py --help
python main.py samples/match01.mp4 --report
~~~

最后一条命令需要自行准备获授权的录像、assets/templates/minimap_1080.png 和同尺寸灰度掩码 assets/templates/minimap_1080_mask.png。缺少小地图模板会导致识别器无法启动。可选经济栏模板为 assets/templates/economy_header.png，英雄头像放在 assets/hero_icons 下，以英雄名命名 PNG。部分测试依赖模板。

data 中九张 JSON 表为项目规则和布局草稿，数值与坐标需按游戏版本核验。外部大模型接入已移除。录像、模板、比赛数据库及报告均不随源码提供。请仅使用有权分析的素材并遵守游戏规则。
