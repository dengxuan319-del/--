# -*- coding: utf-8 -*-
"""
CLI天气查询工具
功能：
1. 使用requests调用天气API[和风天气]
2. 实现命令行参数解析[argparse]
3. 格式化输出天气信息
"""
import argparse
import requests

def main():
    parser = argparse.ArgumentParser(description="CLI 天气查询工具")
    parser.add_argument("city", help="查询的城市名或城市ID(如beijing)")
    parser.add_argument("--key", required=True, help="和风天气API KEY")
    args = parser.parse_args()

    city = args.city
    api_key = args.key
    # 你的专属API Host
    url = f"https://2akux3chxy.qweatherapi.com/v7/weather/now?location={city}&key={api_key}"

    try:
        # 关闭SSL验证，解决你的网络问题
        response = requests.get(url, verify=False)
        response.raise_for_status()
        data = response.json()
        # 格式化输出主要天气信息
        if data.get("code") == "200":
            now = data["now"]
            print(f"城市：{city}")
            print(f"天气：{now['text']}")
            print(f"温度：{now['temp']}°C")
            print(f"体感温度：{now['feelsLike']}°C")
            print(f"风向：{now['windDir']}")
            print(f"风速：{now['windSpeed']} km/h")
            print(f"湿度：{now['humidity']}%")
            print(f"观测时间：{now['obsTime']}")
        else:
            print(f"API返回错误：{data.get('code')}, {data.get('message', '')}")
    except Exception as e:
        print(f"获取天气信息失败：{e}")

if __name__ == "__main__":
    main()

